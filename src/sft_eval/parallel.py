"""Spawn-based sample evaluation with process-local HTTP clients and SQLite connections."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import TYPE_CHECKING

from threadpoolctl import threadpool_limits

from .cache import Cache
from .client import VLLMClient, bounded_map
from .config import Config, TokenizerOptions
from .data import Sample, canonical, digest
from .tokenization import Tokenizer

if TYPE_CHECKING:
    from .evaluators.base import EvaluationResult

_worker_config: Config | None = None
_thread_limits = None


def _initialize_worker(config_data: dict):
    global _worker_config, _thread_limits
    _worker_config = Config.model_validate(config_data)
    # Avoid multiplying CPU thread pools inside each Python worker process.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _thread_limits = threadpool_limits(limits=1)


@lru_cache(maxsize=4)
def _tokenizer(options_json: str) -> Tokenizer:
    return Tokenizer(TokenizerOptions.model_validate(json.loads(options_json)))


def _evaluate_batch(metric: str, samples: list[Sample], domain: str, concurrency: int) -> dict:
    """Top-level, pickleable entry point; no parent-owned client/cache crosses processes."""
    from .evaluators import EVALUATORS
    from .evaluators.base import EvaluationContext

    if _worker_config is None:
        raise RuntimeError("evaluation worker was not initialized")
    config = _worker_config.model_copy(update={"processes": 1, "concurrency": concurrency})

    async def run():
        cache = Cache(config.cache.path, config.cache.enabled)
        client = VLLMClient(concurrency)
        try:
            tokenizer = naturalness_tokenizer = None
            try:
                if metric == "context_length":
                    tokenizer = _tokenizer(canonical(config.tokenizer.model_dump()))
                elif metric == "naturalness":
                    options = config.naturalness.tokenizer or config.tokenizer
                    naturalness_tokenizer = _tokenizer(canonical(options.model_dump()))
                context = EvaluationContext(
                    config, domain, cache, client, tokenizer, naturalness_tokenizer
                )
                result = await EVALUATORS[metric]().evaluate(samples, context)
                rows = result.rows
            except Exception as exc:
                rows = [
                    {f"{metric}_status": "error", f"{metric}_error": f"{type(exc).__name__}: {exc}"}
                    for _ in samples
                ]
            return {
                "rows": rows,
                "cache_hits": cache.hits,
                "cache_misses": cache.misses,
                "pid": os.getpid(),
            }
        finally:
            await client.close()
            cache.close()

    return asyncio.run(run())


class ProcessEvaluator:
    """Bound task submission and preserve input order while reusing spawned workers."""

    def __init__(self, config: Config):
        self.config = config
        self.worker_pids: set[int] = set()
        self.executor = ProcessPoolExecutor(
            max_workers=config.processes,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(config.model_dump(mode="json"),),
        )

    async def evaluate(
        self,
        metric: str,
        samples: list[Sample],
        domain: str,
        cache: Cache,
    ) -> EvaluationResult:
        from .evaluators.base import EvaluationResult

        # Coalesce identical scoring inputs before dispatch, including duplicates in
        # different batches. Process-local cache checks alone would race on new rows.
        unique_samples = []
        positions = {}
        mapping = []
        for sample in samples:
            key = digest([sample.payload, sample.reference])
            if key not in positions:
                positions[key] = len(unique_samples)
                unique_samples.append(sample)
            mapping.append(positions[key])
        size = self.config.process_batch_size
        batches = [
            unique_samples[start : start + size] for start in range(0, len(unique_samples), size)
        ]
        workers = self.config.processes
        if metric in {"correctness", "alignment", "naturalness"}:
            workers = min(workers, self.config.concurrency)
        per_worker_concurrency = max(1, self.config.concurrency // workers)
        loop = asyncio.get_running_loop()

        async def submit(batch):
            result = await loop.run_in_executor(
                self.executor,
                _evaluate_batch,
                metric,
                batch,
                domain,
                per_worker_concurrency,
            )
            self.worker_pids.add(result["pid"])
            cache.hits += result["cache_hits"]
            cache.misses += result["cache_misses"]
            return result["rows"]

        results = await bounded_map(batches, submit, workers)
        rows = [row for batch in results for row in batch]
        return EvaluationResult([rows[position] for position in mapping])

    async def close(self):
        await asyncio.to_thread(self.executor.shutdown, wait=True, cancel_futures=True)
