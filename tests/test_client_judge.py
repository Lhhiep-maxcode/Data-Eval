import asyncio
import json

import httpx
import pytest

from sft_eval.client import VLLMClient, bounded_map, server_error_reason
from sft_eval.config import Endpoint, JudgeOptions
from sft_eval.evaluators.judge import CorrectnessEvaluator


def test_bounded_workers_and_http_concurrency():
    async def run():
        active = peak = 0

        async def transport(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.001)
            active -= 1
            return httpx.Response(200, json={"ok": True})

        client = VLLMClient(3, transport=httpx.MockTransport(transport))
        try:

            async def worker(value):
                await client.post(Endpoint(model="test"), "completions", {"prompt": str(value)})
                return value * 2

            result = await bounded_map(list(range(60)), worker, 8)
            assert result == [i * 2 for i in range(60)]
            assert peak == 3
        finally:
            await client.close()

    asyncio.run(run())


def test_http_retries_and_nonretryable_status(monkeypatch):
    async def run():
        calls = 0

        async def transport(request):
            nonlocal calls
            calls += 1
            return httpx.Response(
                429 if calls == 1 else 200, json={"ok": True}, headers={"Retry-After": "0"}
            )

        client = VLLMClient(1, transport=httpx.MockTransport(transport))
        try:
            assert await client.post(Endpoint(model="test"), "embeddings", {"input": ["a"]})
            assert calls == 2
        finally:
            await client.close()

        calls = 0

        async def invalid(request):
            nonlocal calls
            calls += 1
            return httpx.Response(400, json={"error": "invalid prompt"})

        client = VLLMClient(1, transport=httpx.MockTransport(invalid))
        try:
            with pytest.raises(RuntimeError):
                await client.post(Endpoint(model="test"), "completions", {})
            assert calls == 1
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "Maximum context length is 32768 tokens; got 40000 tokens"}},
        {"message": "Maximum context length is 32768 tokens; got 40000 tokens"},
    ],
)
def test_failed_http_request_includes_server_reason(body):
    async def run():
        def transport(request):
            return httpx.Response(400, json=body)

        client = VLLMClient(1, transport=httpx.MockTransport(transport))
        try:
            with pytest.raises(RuntimeError, match="HTTP 400: Maximum context length is 32768"):
                await client.post(Endpoint(model="test"), "embeddings", {"input": ["test"]})
        finally:
            await client.close()

    asyncio.run(run())


def test_structured_diagnostics_omit_validation_inputs_and_credentials():
    response = httpx.Response(
        400,
        json={
            "detail": [
                {
                    "msg": "Input must be a list",
                    "input": "Private dataset contents",
                }
            ]
        },
    )
    assert server_error_reason(response, {}, None) == "Input must be a list"
    response = httpx.Response(
        400,
        json={
            "error": {
                "message": "Rejected Private dataset contents; credential=secret-api-key",
            }
        },
    )
    assert (
        server_error_reason(response, {"input": ["Private dataset contents"]}, "secret-api-key")
        == "Rejected [request text omitted]; credential=[redacted]"
    )
    assert server_error_reason(httpx.Response(400, text="arbitrary server HTML"), {}, None) is None


@pytest.mark.parametrize("score", [0, 6, 2.5, True, "5"])
def test_judge_rejects_invalid_scores(make_context, sample, score):
    context = make_context(endpoints={"judge": Endpoint(model="test")})

    class Client:
        async def post(self, endpoint, route, body):
            return {
                "choices": [{"message": {"content": json.dumps({"score": score, "reason": "x"})}}]
            }

    context.client = Client()
    result = asyncio.run(CorrectnessEvaluator().evaluate([sample], context))
    assert result.rows[0]["correctness_status"] == "error"
    assert "correctness_score" not in result.rows[0]


def test_success_cache_prompt_invalidation_and_failed_sample_resumption(make_context, sample):
    context = make_context(endpoints={"judge": Endpoint(model="test")})
    calls = 0
    bodies = []

    class Client:
        async def post(self, endpoint, route, body):
            nonlocal calls
            calls += 1
            bodies.append(body)
            if calls == 1:
                raise RuntimeError("temporary failure")
            return {"choices": [{"message": {"content": '{"score":5,"reason":"correct"}'}}]}

    context.client = Client()
    evaluator = CorrectnessEvaluator()
    assert (
        asyncio.run(evaluator.evaluate([sample], context)).rows[0]["correctness_status"] == "error"
    )
    assert (
        asyncio.run(evaluator.evaluate([sample, sample], context)).rows[0]["correctness_score"] == 5
    )
    assert calls == 2
    asyncio.run(evaluator.evaluate([sample], context))
    assert calls == 2
    context.config.correctness = JudgeOptions(
        system_prompt='Evaluate {domain}. Example JSON: {"score": 5}',
    )
    asyncio.run(evaluator.evaluate([sample], context))
    assert calls == 3
    assert 'Example JSON: {"score": 5}' in bodies[-1]["messages"][0]["content"]


def test_judge_abstention(make_context, sample):
    context = make_context(endpoints={"judge": Endpoint(model="test")})

    class Client:
        async def post(self, endpoint, route, body):
            return {"choices": [{"message": {"content": '{"score":null,"reason":"No evidence"}'}}]}

    context.client = Client()
    result = asyncio.run(CorrectnessEvaluator().evaluate([sample], context))
    assert result.rows[0]["correctness_status"] == "abstained"
    assert result.rows[0]["correctness_score"] is None
