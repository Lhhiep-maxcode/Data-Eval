from pathlib import Path

import pytest

from sft_eval.cache import Cache
from sft_eval.client import VLLMClient
from sft_eval.config import Config, TokenizerOptions
from sft_eval.data import parse_sample
from sft_eval.evaluators.base import EvaluationContext
from sft_eval.tokenization import Tokenizer


@pytest.fixture
def sample():
    return parse_sample(
        {
            "messages": [
                {"role": "user", "content": "Add 2 and 3."},
                {"role": "assistant", "content": "5"},
            ],
            "reference": "5",
        },
        1,
    )


@pytest.fixture
def make_context(tmp_path):
    resources = []

    def factory(**overrides):
        config = Config(
            metrics=["context_length"],
            tokenizer=TokenizerOptions(backend="byte", use_chat_template=False),
            **overrides,
        )
        cache = Cache(tmp_path / f"cache-{len(resources)}.sqlite3")
        client = VLLMClient(config.concurrency)
        resources.append((cache, client))
        return EvaluationContext(config, "general", cache, client, Tokenizer(config.tokenizer))

    yield factory
    import asyncio

    for cache, client in resources:
        cache.close()
        asyncio.run(client.close())


@pytest.fixture
def repository_root():
    return Path(__file__).resolve().parents[1]
