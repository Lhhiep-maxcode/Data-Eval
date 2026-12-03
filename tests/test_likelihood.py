import asyncio
import math

import pytest

from sft_eval.config import Endpoint, NaturalnessOptions
from sft_eval.evaluators.naturalness import (
    NaturalnessEvaluator,
    parse_prompt_logprobs,
    perplexity_fields,
)
from sft_eval.statistics import summarize_metric


def prompt_result(ids, values=None):
    values = values or [-token / 10 for token in ids]
    return {
        "choices": [
            {
                "prompt_logprobs": [None]
                + [
                    {str(token): {"logprob": value}, "99999": {"logprob": -0.00001}}
                    for token, value in zip(ids[1:], values[1:])
                ]
            }
        ]
    }


def test_select_actual_prompt_token_instead_of_top_candidate():
    assert parse_prompt_logprobs(prompt_result([1, 2, 3]), [1, 2, 3]) == [None, -0.2, -0.3]
    with pytest.raises(ValueError, match="actual prompt token"):
        parse_prompt_logprobs({"choices": [{"prompt_logprobs": [None, {"99": -0.1}]}]}, [1, 2])
    with pytest.raises(ValueError, match="length"):
        parse_prompt_logprobs(prompt_result([1, 2]), [1, 2, 3])
    result = prompt_result([1, 2])
    result["choices"][0]["prompt_token_ids"] = [1, 3]
    with pytest.raises(ValueError, match="IDs differ"):
        parse_prompt_logprobs(result, [1, 2])


def test_echo_fallback_excludes_completion_token():
    result = {"choices": [{"logprobs": {"token_logprobs": [None, -2, -4, -100]}}]}
    assert parse_prompt_logprobs(result, [1, 2, 3]) == [None, -2, -4]


def test_overlapping_windows_count_every_target_once(make_context, sample):
    context = make_context(
        endpoints={"naturalness": Endpoint(model="test")},
        naturalness=NaturalnessOptions(max_context_tokens=4, stride=2),
    )
    requests = []

    class Client:
        async def post(self, endpoint, route, body):
            requests.append(body)
            return prompt_result(body["prompt"])

    class Tokens:
        def split(self, sample):
            return list(range(1, 11)), 6

    context.client = Client()
    context.naturalness_tokenizer = Tokens()
    result = asyncio.run(NaturalnessEvaluator().score(sample, context))
    assert len(requests) == 5
    assert all(len(body["prompt"]) <= 4 for body in requests)
    assert result["instruction_scored_tokens"] == 5
    assert result["response_scored_tokens"] == 4
    assert result["instruction_nll_sum"] == pytest.approx(sum(range(2, 7)) / 10)
    assert result["response_nll_sum"] == pytest.approx(sum(range(7, 11)) / 10)
    assert result["response_perplexity"] == pytest.approx(math.exp(0.85))


def test_independent_response_does_not_include_instruction(make_context, sample):
    context = make_context(
        endpoints={"naturalness": Endpoint(model="test")},
        naturalness=NaturalnessOptions(
            response_conditioning="independent", max_context_tokens=10, stride=4
        ),
    )
    prompts = []

    class Client:
        async def post(self, endpoint, route, body):
            prompts.append(body["prompt"])
            return prompt_result(body["prompt"])

    class Tokens:
        def split(self, sample):
            return [1, 2, 3, 4, 5], 3

        def independent_response(self, ids):
            return [99] + ids

    context.client = Client()
    context.naturalness_tokenizer = Tokens()
    result = asyncio.run(NaturalnessEvaluator().score(sample, context))
    assert prompts == [[1, 2, 3], [99, 4, 5]]
    assert result["response_scored_tokens"] == 2


def test_weighted_corpus_perplexity_and_overflow():
    rows = []
    for values in ([-1], [-3, -3, -3]):
        fields = perplexity_fields(values, "response")
        rows.append(
            {"naturalness_status": "ok", **{f"naturalness_{k}": v for k, v in fields.items()}}
        )
    statistics = summarize_metric("naturalness", rows, {})
    assert statistics["response_corpus_perplexity"] == pytest.approx(math.exp(2.5))
    fields = perplexity_fields([-1000], "response")
    assert fields["response_perplexity"] is None
    assert fields["response_perplexity_overflow"]
    assert fields["response_mean_nll"] == 1000
