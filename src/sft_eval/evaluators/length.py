from ..data import Sample
from .base import EvaluationContext, SampleEvaluator


class ContextLengthEvaluator(SampleEvaluator):
    name = "context_length"

    def dependencies(self, context: EvaluationContext) -> dict:
        return context.config.tokenizer.model_dump()

    async def score(self, sample: Sample, context: EvaluationContext) -> dict:
        full, boundary = context.tokenizer.split(sample)
        return {
            "instruction_tokens": boundary,
            "response_tokens": len(full) - boundary,
            "total_tokens": len(full),
            "unit": "bytes" if context.config.tokenizer.backend == "byte" else "tokens",
        }
