from __future__ import annotations

import asyncio
import hashlib
import re

import numpy as np
from sklearn import config_context
from sklearn.neighbors import NearestNeighbors

from ..data import Sample, digest
from .base import EvaluationContext, EvaluationResult, Evaluator


def normalize_record(value, whitespace: bool, casefold: bool):
    if isinstance(value, str):
        value = re.sub(r"\s+", " ", value).strip() if whitespace else value
        return value.casefold() if casefold else value
    if isinstance(value, list):
        return [normalize_record(item, whitespace, casefold) for item in value]
    if isinstance(value, dict):
        return {key: normalize_record(item, whitespace, casefold) for key, item in value.items()}
    return value


class RedundancyEvaluator(Evaluator):
    name = "redundancy"

    @staticmethod
    def compute(samples: list[Sample], context: EvaluationContext) -> EvaluationResult:
        options = context.config.redundancy
        count = len(samples)
        parent = list(range(count))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left, right):
            left, right = find(left), find(right)
            parent[max(left, right)] = min(left, right)

        hashes = [
            digest(normalize_record(sample.payload, options.normalize_whitespace, options.casefold))
            for sample in samples
        ]
        first = {}
        for index, fingerprint in enumerate(hashes):
            first.setdefault(fingerprint, index)
            union(first[fingerprint], index)
        exact_unique = len(first)
        nearest = [None] * count
        similarities = [None] * count
        backend = "disabled"
        semantic_error = None
        if options.near_duplicates:
            semantic_error = context.semantic_info.get("embedding_error")
            if context.embeddings is None and count > 1 and semantic_error is None:
                semantic_error = "near duplicate detection requires embeddings"
        if options.near_duplicates and context.embeddings is not None and count > 1:
            embeddings = context.embeddings
            neighbors = min(options.neighbors + 1, count)
            backend = options.search
            if backend == "auto":
                backend = "approximate" if count > 5000 else "exact"
            if backend == "approximate" and count < 4:
                backend = "exact"
            if backend == "approximate":
                from pynndescent import NNDescent

                search = NNDescent(
                    embeddings,
                    metric="cosine",
                    n_neighbors=neighbors,
                    random_state=context.config.seed,
                    n_jobs=1,
                )
                all_indices, all_distances = search.neighbor_graph
            else:
                search = NearestNeighbors(
                    n_neighbors=neighbors, metric="cosine", algorithm="brute", n_jobs=1
                ).fit(embeddings)
            for begin in range(0, count, options.batch_size):
                end = min(begin + options.batch_size, count)
                if backend == "approximate":
                    indices, distances = all_indices[begin:end], all_distances[begin:end]
                else:
                    with config_context(working_memory=128):
                        distances, indices = search.kneighbors(embeddings[begin:end])
                for offset, (matches, dissimilarities) in enumerate(zip(indices, distances)):
                    index = begin + offset
                    for neighbor, distance in zip(matches, dissimilarities):
                        neighbor = int(neighbor)
                        if neighbor == index or neighbor < 0:
                            continue
                        similarity = float(np.clip(1 - distance, -1, 1))
                        if similarities[index] is None or similarity > similarities[index]:
                            nearest[index], similarities[index] = neighbor, similarity
                        if similarity + 1e-7 >= options.threshold:
                            union(index, neighbor)
        roots = [find(index) for index in range(count)]
        groups = len(set(roots))
        near_available = options.near_duplicates and semantic_error is None
        rows = []
        for index, sample in enumerate(samples):
            exact = first[hashes[index]] != index
            rows.append(
                {
                    "redundancy_status": "error" if semantic_error else "ok",
                    **({"redundancy_error": semantic_error} if semantic_error else {}),
                    "redundancy_exact_group": hashes[index],
                    "redundancy_is_exact_duplicate": exact,
                    "redundancy_is_near_duplicate": (
                        not exact and roots[index] != index if near_available else None
                    ),
                    "redundancy_group": samples[roots[index]].source_index,
                    "redundancy_nearest_source_index": (
                        samples[nearest[index]].source_index if nearest[index] is not None else None
                    ),
                    "redundancy_nearest_similarity": similarities[index],
                }
            )
        return EvaluationResult(
            rows,
            {
                "exact_unique_samples": exact_unique,
                "exact_duplicate_count": count - exact_unique,
                "exact_duplicate_rate": (count - exact_unique) / count,
                "near_duplicate_count": exact_unique - groups if near_available else None,
                "near_duplicate_rate": (exact_unique - groups) / count if near_available else None,
                "combined_duplicate_rate": (count - groups) / count if near_available else None,
                "combined_groups": groups if near_available else None,
                "near_duplicates_enabled": options.near_duplicates,
                "near_status": "error"
                if semantic_error
                else ("ok" if near_available else "disabled"),
                "threshold": options.threshold,
                "search_backend": backend,
                "neighbors": options.neighbors,
                "scope": "within each selected dataset",
                "grouping": "connected components; near rate counts removals after exact",
            },
        )

    async def evaluate(self, samples: list[Sample], context: EvaluationContext) -> EvaluationResult:
        key = context.cache.key(
            "redundancy_dataset",
            {
                "options": context.config.redundancy.model_dump(),
                "seed": context.config.seed,
                "samples": [(sample.source_index, sample.content_id) for sample in samples],
                "embeddings": hashlib.sha256(context.embeddings.tobytes()).hexdigest()
                if context.embeddings is not None
                else None,
                "embedding_error": context.semantic_info.get("embedding_error"),
            },
        )
        cached = context.cache.get(key)
        if cached is not None:
            return EvaluationResult(cached["rows"], cached["statistics"])
        result = await asyncio.to_thread(self.compute, samples, context)
        if all(row["redundancy_status"] == "ok" for row in result.rows):
            context.cache.set(key, {"rows": result.rows, "statistics": result.statistics})
        return result
