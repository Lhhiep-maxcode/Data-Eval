from __future__ import annotations

import asyncio
import json
import os
import random
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

import httpx

from .config import Endpoint

T = TypeVar("T")
R = TypeVar("R")


def server_error_reason(response: httpx.Response, body: dict, api_key: str | None) -> str | None:
    """Keep structured API diagnostics, omitting validation inputs and known secrets/text."""
    try:
        parsed = response.json()
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    error = parsed.get("error", parsed)
    message = error.get("message") if isinstance(error, dict) else error
    if not isinstance(message, str):
        detail = parsed.get("detail")
        if isinstance(detail, list):
            message = "; ".join(
                str(item["msg"])
                for item in detail[:5]
                if isinstance(item, dict) and isinstance(item.get("msg"), str)
            )
        else:
            message = detail
    if not isinstance(message, str) or not message.strip():
        return None

    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from strings(item)

    if api_key:
        message = message.replace(api_key, "[redacted]")
    for field in ("input", "prompt", "messages"):
        for value in strings(body.get(field)):
            if len(value) >= 8:
                for representation in (
                    value,
                    json.dumps(value, ensure_ascii=True)[1:-1],
                    json.dumps(value, ensure_ascii=False)[1:-1],
                ):
                    message = message.replace(representation, "[request text omitted]")
    return " ".join(message.split())[:1500]


async def bounded_map(
    items: Sequence[T], worker: Callable[[T], Awaitable[R]], limit: int
) -> list[R]:
    """Use a bounded number of tasks, even for millions of input rows."""
    iterator = iter(enumerate(items))
    results = [None] * len(items)

    async def consume():
        for index, item in iterator:
            results[index] = await worker(item)

    tasks = [asyncio.create_task(consume()) for _ in range(min(limit, len(items)))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return results


class VLLMClient:
    def __init__(self, concurrency: int, transport: httpx.AsyncBaseTransport | None = None):
        self.semaphore = asyncio.Semaphore(concurrency)
        self.http = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency),
            transport=transport,
        )

    async def post(self, endpoint: Endpoint, route: str, body: dict) -> dict:
        headers = {}
        api_key = None
        if endpoint.api_key_env:
            api_key = os.environ.get(endpoint.api_key_env)
            if not api_key:
                raise ValueError(f"environment variable {endpoint.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {api_key}"
        # Essential metric fields win over extra_body, which can add vLLM-specific options.
        payload = {**endpoint.extra_body, **body, "model": endpoint.model, "stream": False}
        if route == "embeddings":
            payload.pop("stream", None)
        for attempt in range(endpoint.retries + 1):
            try:
                async with self.semaphore:
                    response = await self.http.post(
                        endpoint.base_url.rstrip("/") + "/" + route,
                        json=payload,
                        headers=headers,
                        timeout=endpoint.timeout,
                    )
                    response.raise_for_status()
                    result = response.json()
                    if not isinstance(result, dict):
                        raise ValueError("server returned a non-object response")
                    return result
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                retryable = not isinstance(exc, httpx.HTTPStatusError) or (
                    exc.response.status_code in {408, 429} or exc.response.status_code >= 500
                )
                if not retryable or attempt == endpoint.retries:
                    detail = (
                        f"HTTP {exc.response.status_code}"
                        if isinstance(exc, httpx.HTTPStatusError)
                        else type(exc).__name__
                    )
                    if isinstance(exc, httpx.HTTPStatusError):
                        reason = server_error_reason(exc.response, body, api_key)
                        if reason:
                            detail += f": {reason}"
                    raise RuntimeError(f"{route} request failed: {detail}") from exc
                delay = min(2**attempt + random.random(), 30)
                if isinstance(exc, httpx.HTTPStatusError):
                    try:
                        delay = min(float(exc.response.headers.get("retry-after", delay)), 60)
                    except ValueError:
                        pass
                await asyncio.sleep(max(0, delay))
        raise AssertionError("unreachable")

    async def close(self):
        await self.http.aclose()
