from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import logging
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

from . import __version__
from .cache import Cache
from .client import VLLMClient
from .config import Config
from .data import digest, load_dataset
from .embeddings import embed_samples
from .evaluators import EVALUATORS, DiversityEvaluator, EvaluationContext, EvaluationResult
from .parallel import ProcessEvaluator
from .reporting import write_artifacts
from .statistics import summarize_metric
from .tokenization import Tokenizer

log = logging.getLogger(__name__)


def provenance(config: Config) -> dict:
    packages = {}
    for package in (
        "numpy",
        "pandas",
        "scikit-learn",
        "umap-learn",
        "transformers",
        "sentence-transformers",
        "plotly",
        "matplotlib",
        "playwright",
        "httpx",
        "pyarrow",
    ):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "framework_version": __version__,
        "python": platform.python_version(),
        "packages": packages,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.seed,
        "config": config.model_dump(mode="json"),
    }


async def evaluate(config: Config) -> dict:
    config.validate_run()
    run = provenance(config)
    datasets = [load_dataset(options, config.seed) for options in config.datasets]
    samples = [sample for dataset in datasets for sample in dataset.samples]
    cache = Cache(config.cache.path, config.cache.enabled)
    client = VLLMClient(config.concurrency)
    sample_metrics = {"correctness", "alignment", "naturalness", "context_length"}
    process_evaluator = (
        ProcessEvaluator(config)
        if (config.processes > 1 and sample_metrics.intersection(config.metrics))
        else None
    )
    run["execution"] = {
        "processes": config.processes,
        "process_batch_size": config.process_batch_size,
        "concurrency_limit": config.concurrency,
        "worker_pids": [],
    }
    embeddings = labels = coordinates = None
    semantic_info = {}
    space_id = None
    needs_embeddings = "diversity" in config.metrics or (
        "redundancy" in config.metrics and config.redundancy.near_duplicates
    )
    frames = []
    all_statistics = {"schema_version": 1, "run": run, "datasets": {}}
    try:
        tokenizer = None
        naturalness_tokenizer = None
        # Tokenizer initialization failures become sample errors; unaffected metrics can finish.
        tokenizer_error = naturalness_tokenizer_error = None
        if "context_length" in config.metrics and process_evaluator is None:
            try:
                tokenizer = await asyncio.to_thread(Tokenizer, config.tokenizer)
            except Exception as exc:
                tokenizer_error = f"{type(exc).__name__}: {exc}"
        if "naturalness" in config.metrics and process_evaluator is None:
            options = config.naturalness.tokenizer or config.tokenizer
            try:
                naturalness_tokenizer = (
                    tokenizer
                    if tokenizer and options == config.tokenizer
                    else (await asyncio.to_thread(Tokenizer, options))
                )
            except Exception as exc:
                naturalness_tokenizer_error = f"{type(exc).__name__}: {exc}"
        if needs_embeddings:
            log.info("Embedding %d pooled selected samples", len(samples))
            try:
                embeddings = await embed_samples(samples, config, cache, client)
            except Exception as exc:
                semantic_info["embedding_error"] = f"{type(exc).__name__}: {exc}"
                log.error("Embeddings failed: %s", semantic_info["embedding_error"])
        if "diversity" in config.metrics and embeddings is not None:
            try:
                space_id = digest(
                    {
                        "embeddings": config.embedding.model_dump(),
                        "diversity": config.diversity.model_dump(),
                        "seed": config.seed,
                        "data": digest([sample.content_id for sample in samples]),
                        "vectors": hashlib.sha256(embeddings.tobytes()).hexdigest(),
                    }
                )
                key = cache.key("diversity_space", space_id)
                fitted = cache.get(key)
                if fitted is None:
                    labels, coordinates, info = await asyncio.to_thread(
                        DiversityEvaluator.fit, embeddings, config
                    )
                    fitted = {
                        "labels": labels.tolist(),
                        "coordinates": coordinates.tolist() if coordinates is not None else None,
                        "info": info,
                    }
                    cache.set(key, fitted)
                labels = np.asarray(fitted["labels"], dtype=int)
                coordinates = np.asarray(fitted["coordinates"]) if fitted["coordinates"] else None
                semantic_info.update(fitted["info"])
            except Exception as exc:
                semantic_info["diversity_error"] = f"{type(exc).__name__}: {exc}"
                log.error("Diversity fitting failed: %s", semantic_info["diversity_error"])
        offset = 0
        for dataset in datasets:
            name = dataset.options.name
            count = len(dataset.samples)
            context = EvaluationContext(
                config,
                dataset.options.domain,
                cache,
                client,
                tokenizer,
                naturalness_tokenizer,
                embeddings[offset : offset + count] if embeddings is not None else None,
                labels[offset : offset + count] if labels is not None else None,
                coordinates[offset : offset + count] if coordinates is not None else None,
                semantic_info,
                process_evaluator,
            )
            rows = [sample.row(name) for sample in dataset.samples]
            metric_statistics = {}
            for metric in config.metrics:
                log.info("%s: %s (%d samples)", name, metric, count)
                try:
                    if metric == "context_length" and tokenizer_error:
                        raise RuntimeError(tokenizer_error)
                    if metric == "naturalness" and naturalness_tokenizer_error:
                        raise RuntimeError(naturalness_tokenizer_error)
                    if metric == "diversity" and labels is None:
                        raise RuntimeError(
                            semantic_info.get(
                                "diversity_error",
                                semantic_info.get("embedding_error", "no cluster space"),
                            )
                        )
                    result = await EVALUATORS[metric]().evaluate(dataset.samples, context)
                    if len(result.rows) != count:
                        raise ValueError(f"{metric} did not return exactly one row per sample")
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    result = EvaluationResult(
                        [{f"{metric}_status": "error", f"{metric}_error": error} for _ in rows]
                    )
                for row, scores in zip(rows, result.rows):
                    row.update(scores)
                    if metric == "diversity" and row.get("diversity_status") == "ok":
                        row["diversity_space_id"] = space_id
                metric_statistics[metric] = summarize_metric(metric, result.rows, result.statistics)
            stats = {
                "source_path": str(dataset.options.path),
                "source_sha256": dataset.sha256,
                "source_samples": dataset.source_count,
                "selected_samples": count,
                "domain": dataset.options.domain,
                "input_fields": ["messages"]
                if dataset.options.messages_only
                else (["messages", "tools", "reference"]),
                "metrics": metric_statistics,
            }
            all_statistics["datasets"][name] = stats
            frame = pd.DataFrame(rows)
            frames.append(frame)
            if len(datasets) > 1:
                write_artifacts(
                    config.output_dir / "datasets" / name,
                    frame,
                    {
                        "schema_version": 1,
                        "run": run,
                        "datasets": {name: stats},
                    },
                    config.report,
                    config.seed,
                )
            offset += count
        if process_evaluator is not None:
            run["execution"]["worker_pids"] = sorted(process_evaluator.worker_pids)
        all_statistics["run"]["cache"] = {"hits": cache.hits, "misses": cache.misses}
        all_statistics["run"]["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_artifacts(
            config.output_dir,
            pd.concat(frames, ignore_index=True),
            all_statistics,
            config.report,
            config.seed,
        )
        (config.output_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
        )
        return all_statistics
    finally:
        try:
            if process_evaluator is not None:
                await process_evaluator.close()
        finally:
            await client.close()
            cache.close()


def has_errors(statistics: dict) -> bool:
    return any(
        metric.get("status_counts", {}).get("error", 0)
        for dataset in statistics["datasets"].values()
        for metric in dataset["metrics"].values()
    )
