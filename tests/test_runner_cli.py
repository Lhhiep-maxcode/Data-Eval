import asyncio
import json

import httpx
import pandas as pd
import pytest

from sft_eval import runner
from sft_eval.cli import main
from sft_eval.client import VLLMClient
from sft_eval.config import (
    Config,
    DatasetOptions,
    DiversityOptions,
    EmbeddingOptions,
    Endpoint,
    NaturalnessOptions,
    ReportOptions,
)


def test_all_metrics_mock_vllm_and_resume(tmp_path, repository_root, monkeypatch):
    calls = []

    async def transport(request):
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path.endswith("chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"score":4,"reason":"Checked"}'},
                        }
                    ]
                },
            )
        if request.url.path.endswith("embeddings"):
            # Reverse order tests that vector alignment uses response index, not list order.
            rows = [
                {"index": i, "embedding": [1, (len(text) % 13) / 13, i / 10 + 0.1]}
                for i, text in enumerate(body["input"])
            ]
            return httpx.Response(200, json={"data": rows[::-1]})
        ids = body["prompt"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "prompt_token_ids": ids,
                        "prompt_logprobs": [None]
                        + [
                            {str(token): {"logprob": -2.0}, "999": {"logprob": -0.1}}
                            for token in ids[1:]
                        ],
                    }
                ]
            },
        )

    class Tokens:
        def __init__(self, options):
            pass

        def split(self, sample):
            return [1, 2, 3, 4, 5, 6], 4

    monkeypatch.setattr(runner, "Tokenizer", Tokens)
    monkeypatch.setattr(
        runner,
        "VLLMClient",
        lambda count: VLLMClient(count, transport=httpx.MockTransport(transport)),
    )
    config = Config(
        datasets=[DatasetOptions(name="one", path=repository_root / "examples/demo_a.jsonl")],
        output_dir=tmp_path / "run",
        endpoints={
            key: Endpoint(model=key, base_url="http://test/v1")
            for key in ("judge", "naturalness", "embedding")
        },
        naturalness=NaturalnessOptions(max_context_tokens=5, stride=2),
        diversity=DiversityOptions(n_clusters=3, umap=False),
        report=ReportOptions(export_png=False),
    )
    config.cache.path = tmp_path / "cache.sqlite3"
    statistics = asyncio.run(runner.evaluate(config))
    assert not runner.has_errors(statistics)
    frame = pd.read_parquet(config.output_dir / "sample_scores.parquet")
    assert len(frame) == 8
    assert set(frame["correctness_score"]) == {4}
    assert set(frame["alignment_score"]) == {4}
    assert frame["naturalness_response_perplexity"].iloc[0] == pytest.approx(
        __import__("math").exp(2)
    )
    assert (frame["context_length_total_tokens"] == 6).all()
    assert statistics["datasets"]["one"]["metrics"]["redundancy"]["exact_duplicate_rate"] == 1 / 8
    assert all(
        path.exists()
        for path in [
            config.output_dir / "report.html",
            config.output_dir / "figures",
            config.output_dir / "resolved_config.yaml",
            config.output_dir / "statistics.json",
        ]
    )
    request_count = len(calls)
    again = asyncio.run(runner.evaluate(config))
    assert len(calls) == request_count
    assert again["run"]["cache"]["hits"] > 0


def test_offline_cli_comparison_and_sampled_byte_lengths(tmp_path, repository_root):
    config_path = tmp_path / "offline.yaml"
    config_path.write_text(
        """metrics: [context_length, diversity, redundancy]
tokenizer: {backend: byte, use_chat_template: false}
embedding: {backend: tfidf, max_features: 64}
diversity: {n_clusters: 2, umap: false}
redundancy: {near_duplicates: false}
cache: {enabled: false}
report: {export_png: false}
""",
        "utf-8",
    )
    for name in ("one", "two"):
        assert (
            main(
                [
                    "evaluate",
                    "--config",
                    str(config_path),
                    "--dataset",
                    f"{name}={repository_root / 'examples/demo_a.jsonl'}",
                    "--sample-size",
                    "4",
                    "--output",
                    str(tmp_path / name),
                ]
            )
            == 0
        )
    output = tmp_path / "comparison"
    assert (
        main(
            [
                "compare",
                str(tmp_path / "one"),
                str(tmp_path / "two"),
                "--output",
                str(output),
                "--no-png",
            ]
        )
        == 0
    )
    frame = pd.read_parquet(output / "sample_scores.parquet")
    assert len(frame) == 8
    assert set(frame["context_length_unit"]) == {"bytes"}
    statistics = json.loads((output / "statistics.json").read_text("utf-8"))
    assert set(statistics["datasets"]) == {"one", "two"}
    assert (
        main(
            [
                "compare",
                str(tmp_path / "one"),
                str(tmp_path / "one"),
                "--output",
                str(tmp_path / "bad"),
            ]
        )
        == 1
    )


def test_embedding_failure_still_writes_exact_results(tmp_path, repository_root, monkeypatch):
    async def broken(*args):
        raise RuntimeError("embedding service unavailable")

    monkeypatch.setattr(runner, "embed_samples", broken)
    config = Config(
        datasets=[DatasetOptions(name="demo", path=repository_root / "examples/demo_a.jsonl")],
        metrics=["diversity", "redundancy"],
        output_dir=tmp_path / "failed",
        embedding=EmbeddingOptions(backend="tfidf"),
        report=ReportOptions(export_png=False),
    )
    config.cache.enabled = False
    statistics = asyncio.run(runner.evaluate(config))
    assert runner.has_errors(statistics)
    metrics = statistics["datasets"]["demo"]["metrics"]
    assert metrics["diversity"]["status_counts"]["error"] == 8
    assert metrics["redundancy"]["exact_duplicate_rate"] == 0.125
    assert (config.output_dir / "report.html").exists()
