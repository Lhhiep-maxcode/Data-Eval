from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..cache import Cache
from ..client import VLLMClient, bounded_map
from ..config import Config
from ..data import Sample
from ..tokenization import Tokenizer

if TYPE_CHECKING:
    from ..parallel import ProcessEvaluator


@dataclass
class EvaluationContext:
    config: Config
    domain: str
    cache: Cache
    client: VLLMClient
    tokenizer: Tokenizer | None = None
    naturalness_tokenizer: Tokenizer | None = None
    embeddings: np.ndarray | None = None
    cluster_labels: np.ndarray | None = None
    coordinates: np.ndarray | None = None
    semantic_info: dict = field(default_factory=dict)
    process_evaluator: ProcessEvaluator | None = None


@dataclass
class EvaluationResult:
    rows: list[dict]
    statistics: dict = field(default_factory=dict)


class Evaluator(ABC):
    name: str

    @abstractmethod
    async def evaluate(self, samples: list[Sample], context: EvaluationContext) -> EvaluationResult:
        """Produce one metric-prefixed row per input sample and independent aggregate statistics."""


class SampleEvaluator(Evaluator):
    @abstractmethod
    def dependencies(self, context: EvaluationContext) -> dict:
        """Only inputs affecting this metric, including model/endpoint/prompt identities."""

    @abstractmethod
    async def score(self, sample: Sample, context: EvaluationContext) -> dict:
        """Return unprefixed scalar fields; raise for failures, never substitute a fake score."""

    async def evaluate(self, samples: list[Sample], context: EvaluationContext) -> EvaluationResult:
        if context.process_evaluator is not None:
            return await context.process_evaluator.evaluate(
                self.name, samples, context.domain, context.cache
            )
        dependencies = self.dependencies(context)
        # Avoid sending identical samples more than once in the same concurrent run.
        locks = {}

        async def evaluate_one(sample: Sample):
            import asyncio

            key = context.cache.key(
                self.name,
                {
                    "dependencies": dependencies,
                    "sample": sample.payload,
                    "reference": sample.reference,
                },
            )
            lock = locks.setdefault(key, asyncio.Lock())
            async with lock:
                cached = context.cache.get(key)
                if cached is not None:
                    return {f"{self.name}_{k}": v for k, v in cached.items()}
                try:
                    result = await self.score(sample, context)
                    result.setdefault("status", "ok")
                    context.cache.set(key, result)
                except Exception as exc:
                    result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                return {f"{self.name}_{k}": v for k, v in result.items()}

        rows = await bounded_map(samples, evaluate_one, context.config.concurrency)
        return EvaluationResult(rows)
