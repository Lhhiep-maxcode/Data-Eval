import asyncio

import numpy as np
import pytest

from sft_eval.config import DiversityOptions, RedundancyOptions
from sft_eval.data import parse_sample
from sft_eval.evaluators.diversity import DiversityEvaluator
from sft_eval.evaluators.redundancy import RedundancyEvaluator


def make_sample(text, index):
    return parse_sample(
        {
            "messages": [
                {"role": "user", "content": text},
                {"role": "assistant", "content": "answer"},
            ]
        },
        index,
    )


def test_exact_and_additional_near_rates_are_disjoint(make_context):
    context = make_context(redundancy=RedundancyOptions(threshold=0.99))
    samples = [
        make_sample("same", 1),
        make_sample("same", 2),
        make_sample("paraphrase", 3),
        make_sample("unrelated", 4),
    ]
    context.embeddings = np.array([[1, 0], [1, 0], [0.999, 0.01], [0, 1]], dtype=np.float32)
    result = asyncio.run(RedundancyEvaluator().evaluate(samples, context))
    assert result.statistics["exact_duplicate_rate"] == 0.25
    assert result.statistics["near_duplicate_rate"] == 0.25
    assert result.statistics["combined_duplicate_rate"] == 0.5
    assert [row["redundancy_is_exact_duplicate"] for row in result.rows] == [
        False,
        True,
        False,
        False,
    ]
    assert [row["redundancy_is_near_duplicate"] for row in result.rows] == [
        False,
        False,
        True,
        False,
    ]
    assert result.rows[2]["redundancy_group"] == 1


def test_exact_normalization_and_embedding_failure_keeps_exact_results(make_context):
    context = make_context(redundancy=RedundancyOptions(casefold=True))
    samples = [make_sample("Hello   WORLD", 1), make_sample("hello world", 2)]
    context.semantic_info["embedding_error"] = "server unavailable"
    result = asyncio.run(RedundancyEvaluator().evaluate(samples, context))
    assert result.statistics["exact_duplicate_rate"] == 0.5
    assert result.statistics["near_duplicate_rate"] is None
    assert result.rows[0]["redundancy_status"] == "error"


def test_singleton_and_disabled_near_detection(make_context):
    context = make_context(redundancy=RedundancyOptions(near_duplicates=False))
    result = asyncio.run(RedundancyEvaluator().evaluate([make_sample("only", 1)], context))
    assert result.statistics["exact_duplicate_rate"] == 0
    assert result.statistics["near_duplicate_rate"] is None


def test_approximate_near_search_and_dataset_checkpoint(make_context, monkeypatch):
    context = make_context(
        redundancy=RedundancyOptions(search="approximate", neighbors=3, threshold=0.99)
    )
    samples = [make_sample(str(i), i + 1) for i in range(8)]
    values = np.random.default_rng(42).normal(size=(8, 6)).astype(np.float32)
    values[1] = values[0] + 0.001
    context.embeddings = values / np.linalg.norm(values, axis=1, keepdims=True)
    evaluator = RedundancyEvaluator()
    result = asyncio.run(evaluator.evaluate(samples, context))
    assert result.statistics["search_backend"] == "approximate"
    assert result.statistics["near_duplicate_rate"] == 1 / 8

    def no_recompute(*args):
        raise AssertionError("successful dataset metric should resume from cache")

    monkeypatch.setattr(evaluator, "compute", no_recompute)
    assert asyncio.run(evaluator.evaluate(samples, context)).statistics == result.statistics


def test_shared_space_entropy_uses_global_clusters(make_context):
    context = make_context(diversity=DiversityOptions(n_clusters=9, umap=False))
    context.cluster_labels = np.array([0, 0, 1, 1])
    context.semantic_info = {"global_cluster_count": 4}
    samples = [make_sample(str(i), i + 1) for i in range(4)]
    result = asyncio.run(DiversityEvaluator().evaluate(samples, context))
    assert result.statistics["cluster_distribution"] == {"0": 2, "1": 2, "2": 0, "3": 0}
    assert result.statistics["normalized_cluster_entropy"] == pytest.approx(0.5)


def test_fit_caps_clusters_and_skips_small_umap(make_context):
    context = make_context(diversity=DiversityOptions(n_clusters=20))
    labels, coordinates, info = DiversityEvaluator.fit(np.ones((2, 3)), context.config)
    assert labels.tolist() == [0, 0]
    assert coordinates is None
    assert info["global_cluster_count"] == 1
    assert info["umap_status"].startswith("skipped")
