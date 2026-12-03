import math
import sys

from ..data import Sample
from .base import EvaluationContext, SampleEvaluator


def perplexity_fields(logprobs: list[float], prefix: str) -> dict:
    count = len(logprobs)
    nll_sum = -math.fsum(logprobs)
    nll = nll_sum / count if count else None
    overflow = nll is not None and nll > math.log(sys.float_info.max)
    return {
        f"{prefix}_scored_tokens": count,
        f"{prefix}_nll_sum": nll_sum,
        f"{prefix}_mean_nll": nll,
        f"{prefix}_perplexity": math.exp(nll) if nll is not None and not overflow else None,
        f"{prefix}_perplexity_overflow": overflow,
    }


def parse_prompt_logprobs(result: dict, ids: list[int]) -> list[float | None]:
    choice = result["choices"][0]
    returned_ids = choice.get("prompt_token_ids", result.get("prompt_token_ids"))
    if returned_ids is not None and returned_ids != ids:
        raise ValueError("server prompt token IDs differ from submitted IDs")
    raw = choice.get("prompt_logprobs", result.get("prompt_logprobs"))
    if raw is not None:
        if len(raw) != len(ids):
            raise ValueError("prompt_logprobs length does not match input token IDs")
        values = []
        for position, (token_id, candidates) in enumerate(zip(ids, raw)):
            if position == 0 and candidates is None:
                values.append(None)
                continue
            if not isinstance(candidates, dict):
                raise ValueError("missing prompt logprob at a scored position")
            actual = candidates.get(str(token_id), candidates.get(token_id))
            if actual is None:
                raise ValueError("actual prompt token is missing from prompt_logprobs")
            values.append(actual["logprob"] if isinstance(actual, dict) else actual)
    else:
        # Older vLLM versions expose prompt probabilities through echo + logprobs.
        echoed = (choice.get("logprobs") or {}).get("token_logprobs", [])
        if len(echoed) < len(ids):
            raise ValueError("vLLM response has neither prompt_logprobs nor echoed logprobs")
        values = echoed[: len(ids)]  # Exclude generated completion tokens.
    for index, value in enumerate(values):
        if index == 0 and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError("invalid prompt logprob")
        if not math.isfinite(value) or value > 0:
            raise ValueError("prompt logprobs must be finite and nonpositive")
    return values


class NaturalnessEvaluator(SampleEvaluator):
    name = "naturalness"

    def dependencies(self, context: EvaluationContext) -> dict:
        options = context.config.naturalness
        return {
            "options": options.model_dump(),
            "tokenizer": (options.tokenizer or context.config.tokenizer).model_dump(),
            "endpoint": context.config.endpoints[options.endpoint].model_dump(),
        }

    async def logprobs(self, ids: list[int], context: EvaluationContext) -> list[float | None]:
        options = context.config.naturalness
        output = [None] * len(ids)
        # Each target token is counted once. Overlapping left context is never rescored.
        for target_start in range(1, len(ids), options.stride):
            end = min(target_start + options.stride, len(ids))
            begin = max(0, end - options.max_context_tokens)
            window = ids[begin:end]
            result = await context.client.post(
                context.config.endpoints[options.endpoint],
                "completions",
                {
                    "prompt": window,
                    "max_tokens": 1,
                    "temperature": 0,
                    "prompt_logprobs": 1,
                    "logprobs": 1,
                    "echo": True,
                    "add_special_tokens": False,
                },
            )
            values = parse_prompt_logprobs(result, window)
            output[target_start:end] = values[target_start - begin :]
        return output

    async def score(self, sample: Sample, context: EvaluationContext) -> dict:
        ids, boundary = context.naturalness_tokenizer.split(sample)
        conditional = context.config.naturalness.response_conditioning == "instruction"
        if conditional:
            values = await self.logprobs(ids, context)
            instruction = [v for v in values[:boundary] if v is not None]
            response = [v for v in values[boundary:] if v is not None]
        else:
            instruction = [v for v in await self.logprobs(ids[:boundary], context) if v is not None]
            response_ids = context.naturalness_tokenizer.independent_response(ids[boundary:])
            response = [v for v in await self.logprobs(response_ids, context) if v is not None]
        return {
            **perplexity_fields(instruction, "instruction"),
            **perplexity_fields(response, "response"),
            "response_conditioning": context.config.naturalness.response_conditioning,
        }
