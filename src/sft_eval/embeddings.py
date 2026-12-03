from __future__ import annotations

import asyncio

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .cache import Cache
from .client import VLLMClient, bounded_map
from .config import Config
from .data import Sample, digest


def validate_vectors(values, expected_count: int) -> np.ndarray:
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != expected_count or vectors.shape[1] < 1:
        raise ValueError("embedding response has an invalid shape or inconsistent dimensions")
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("embedding vectors must be finite and nonzero")
    return normalize(vectors, norm="l2", copy=False)


async def embed_samples(samples: list[Sample], config: Config, cache: Cache, client: VLLMClient):
    options = config.embedding
    texts = [sample.text(options.target) for sample in samples]
    if options.backend == "tfidf":
        # Fit jointly for a comparison. Per-text TF-IDF caching would use incompatible IDF weights.
        key = cache.key("tfidf", {"options": options.model_dump(), "corpus": digest(texts)})
        cached = cache.get(key)
        if cached is None:

            def fit():
                return (
                    TfidfVectorizer(
                        max_features=options.max_features,
                        sublinear_tf=True,
                        token_pattern=r"(?u)\b\w+\b",
                    )
                    .fit_transform(texts)
                    .astype(np.float32)
                    .toarray()
                )

            cached = (await asyncio.to_thread(fit)).tolist()
            cache.set(key, cached)
        return validate_vectors(cached, len(samples))

    endpoint = config.endpoints[options.endpoint] if options.backend == "vllm" else None
    dependencies = {
        "options": options.model_dump(),
        "endpoint": endpoint.model_dump() if endpoint else None,
    }
    keys = [cache.key("embedding", {"dependencies": dependencies, "text": text}) for text in texts]
    unique = dict(zip(keys, texts))
    vectors = {}
    missing = []
    for key, text in unique.items():
        cached = cache.get(key)
        if cached is None:
            missing.append((key, text))
        else:
            vectors[key] = cached
    batches = [
        missing[i : i + options.batch_size] for i in range(0, len(missing), options.batch_size)
    ]
    if options.backend == "sentence_transformers" and batches:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("install sft-data-eval[local] for local embedding models") from exc
        model = await asyncio.to_thread(
            SentenceTransformer, options.model, revision=options.revision, device=options.device
        )
        for batch in batches:
            encoded = await asyncio.to_thread(
                model.encode,
                [text for _, text in batch],
                batch_size=options.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            checked = validate_vectors(encoded, len(batch))
            for (key, _), vector in zip(batch, checked.tolist()):
                vectors[key] = vector
                cache.set(key, vector)
    elif batches:

        async def encode_batch(batch):
            result = await client.post(endpoint, "embeddings", {"input": [t for _, t in batch]})
            data = result.get("data")
            if not isinstance(data, list) or len(data) != len(batch):
                raise ValueError("embedding endpoint returned an incorrect number of vectors")
            indexed = {item["index"]: item["embedding"] for item in data}
            if set(indexed) != set(range(len(batch))):
                raise ValueError("embedding endpoint returned invalid or duplicate indices")
            checked = validate_vectors([indexed[i] for i in range(len(batch))], len(batch))
            for (key, _), vector in zip(batch, checked.tolist()):
                vectors[key] = vector
                cache.set(key, vector)

        await bounded_map(batches, encode_batch, config.concurrency)
    return validate_vectors([vectors[key] for key in keys], len(samples))
