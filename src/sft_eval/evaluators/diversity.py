from __future__ import annotations

import math

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from ..config import Config
from ..data import Sample
from .base import EvaluationContext, EvaluationResult, Evaluator


class DiversityEvaluator(Evaluator):
    name = "diversity"

    @staticmethod
    def fit(embeddings: np.ndarray, config: Config) -> tuple[np.ndarray, np.ndarray | None, dict]:
        options = config.diversity
        unique_count = len({vector.tobytes() for vector in embeddings})
        requested = min(options.n_clusters, unique_count)
        if requested == 1:
            labels = np.zeros(len(embeddings), dtype=int)
        else:
            labels = MiniBatchKMeans(
                n_clusters=requested,
                batch_size=max(options.batch_size, requested),
                n_init=3,
                random_state=config.seed,
                reassignment_ratio=0,
            ).fit_predict(embeddings)
        # Some fitted centroids can be empty; entropy uses actual nonempty global clusters.
        _, labels = np.unique(labels, return_inverse=True)
        info = {
            "global_cluster_count": len(set(labels.tolist())),
            "requested_cluster_count": options.n_clusters,
            "embedding_backend": config.embedding.backend,
            "embedding_target": config.embedding.target,
            "fit_scope": "pooled selected samples across all datasets in this run",
            "umap_status": "disabled",
        }
        coordinates = None
        if options.umap:
            if len(embeddings) < 4 or unique_count < 3:
                info["umap_status"] = "skipped: need >=4 samples and >=3 unique embeddings"
            else:
                import umap

                coordinates = umap.UMAP(
                    n_components=2,
                    n_neighbors=min(options.umap_neighbors, len(embeddings) - 1),
                    min_dist=options.umap_min_dist,
                    metric="cosine",
                    init="random",
                    random_state=config.seed,
                    transform_seed=config.seed,
                    n_jobs=1,
                ).fit_transform(embeddings)
                if not np.isfinite(coordinates).all():
                    raise ValueError("UMAP returned nonfinite coordinates")
                info["umap_status"] = "ok"
        return labels, coordinates, info

    async def evaluate(self, samples: list[Sample], context: EvaluationContext) -> EvaluationResult:
        if context.cluster_labels is None:
            raise ValueError("diversity requires fitted cluster assignments")
        labels = context.cluster_labels
        cluster_count = context.semantic_info["global_cluster_count"]
        counts = np.bincount(labels, minlength=cluster_count)
        probabilities = counts[counts > 0] / len(samples)
        entropy = -float(np.sum(probabilities * np.log(probabilities)))
        normalized = entropy / math.log(cluster_count) if cluster_count > 1 else 0.0
        rows = []
        for index, cluster in enumerate(labels):
            row = {"diversity_status": "ok", "diversity_cluster": int(cluster)}
            if context.coordinates is not None:
                row.update(
                    diversity_umap_x=float(context.coordinates[index, 0]),
                    diversity_umap_y=float(context.coordinates[index, 1]),
                )
            rows.append(row)
        return EvaluationResult(
            rows,
            {
                **context.semantic_info,
                "observed_clusters": int(np.count_nonzero(counts)),
                "cluster_distribution": {str(i): int(n) for i, n in enumerate(counts)},
                "cluster_proportions": {
                    str(i): float(n / len(samples)) for i, n in enumerate(counts)
                },
                "entropy": max(0.0, entropy),
                "normalized_cluster_entropy": max(0.0, min(1.0, normalized)),
            },
        )
