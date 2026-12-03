from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

from .config import DatasetOptions


def canonical(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Sample:
    source_index: int
    messages: list[dict]
    tools: list[dict]
    reference: Any = None
    original_id: str | None = None
    messages_only: bool = True

    @property
    def payload(self) -> dict:
        if self.messages_only:
            return {"messages": self.messages}
        return {"messages": self.messages, "tools": self.tools}

    @property
    def judge_payload(self) -> dict:
        if self.messages_only:
            return self.payload
        return {**self.payload, "reference": self.reference}

    @property
    def content_id(self) -> str:
        return digest(self.payload)

    @property
    def instruction(self) -> str:
        return canonical({**self.payload, "messages": self.messages[:-1]})

    @property
    def response(self) -> str:
        message = {k: v for k, v in self.messages[-1].items() if k != "role"}
        if set(message) == {"content"} and isinstance(message["content"], str):
            return message["content"]
        return canonical(message)

    def text(self, target: str) -> str:
        if target == "instruction":
            return self.instruction
        if target == "response":
            return self.response
        return self.instruction + "\n\nASSISTANT:\n" + self.response

    def row(self, dataset: str) -> dict:
        return {
            "dataset": dataset,
            "sample_id": f"{dataset}:{self.source_index}:{self.content_id[:16]}",
            "source_index": self.source_index,
            "original_id": self.original_id,
            "content_id": self.content_id,
            "instruction": self.instruction,
            "response": self.response,
            "messages_json": canonical(self.messages),
            "tools_json": canonical(self.tools),
            "reference_json": canonical(self.reference),
        }


@dataclass
class Dataset:
    options: DatasetOptions
    samples: list[Sample]
    source_count: int
    sha256: str


def parse_sample(record: dict, index: int, messages_only: bool = True) -> Sample:
    if not isinstance(record, dict):
        raise ValueError("each line must be a JSON object")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("messages must contain context and a final assistant message")
    normalized = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
            "function",
        }:
            raise ValueError("each message requires a supported OpenAI role")
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError("message content must be a string, text-parts list, or null")
        if isinstance(content, list) and any(
            not isinstance(p, dict) or p.get("type") != "text" or not isinstance(p.get("text"), str)
            for p in content
        ):
            raise ValueError("this text evaluation framework supports only text content parts")
        if message.get("tool_calls") is not None and not isinstance(message["tool_calls"], list):
            raise ValueError("tool_calls must be a list")
        # OpenAI exports commonly contain null optional fields. They are absent data,
        # not response text, and must not force a plain answer into JSON serialization.
        normalized.append(
            {
                key: value
                for key, value in message.items()
                if (value is not None or key == "content")
                and not (key == "tool_calls" and value == [])
            }
        )
    messages = normalized
    if messages[-1]["role"] != "assistant":
        raise ValueError("the final message must be the assistant response to evaluate")
    if not any(m["role"] == "user" for m in messages[:-1]):
        raise ValueError("conversation must include a user instruction before the response")
    tools = None if messages_only else record.get("tools")
    if tools is None:
        tools = []
    if not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools):
        raise ValueError("tools must be a list of objects")
    original_id = str(record["id"]) if "id" in record else None
    sample = Sample(
        index,
        messages,
        tools,
        None if messages_only else record.get("reference"),
        original_id,
        messages_only,
    )
    canonical(sample.judge_payload)  # Validate evaluated fields, ignoring unrelated metadata.
    return sample


def load_dataset(options: DatasetOptions, seed: int) -> Dataset:
    """Stream validation and seeded reservoir sampling, retaining only the selected rows."""
    rng = random.Random(seed)
    samples: list[Sample] = []
    fingerprint = hashlib.sha256()
    count = 0
    with options.path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            fingerprint.update(raw)
            if not raw.strip():
                continue
            try:
                sample = parse_sample(
                    json.loads(raw.decode("utf-8-sig")), line_number, options.messages_only
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{options.path}:{line_number}: {exc}") from exc
            count += 1
            if options.sample_size is not None:
                if len(samples) < options.sample_size:
                    samples.append(sample)
                else:
                    position = rng.randrange(count)
                    if position < options.sample_size:
                        samples[position] = sample
            elif options.sample_fraction is None or rng.random() < options.sample_fraction:
                samples.append(sample)
    if not samples:
        raise ValueError(f"{options.path}: no selected samples (source rows: {count})")
    samples.sort(key=lambda sample: sample.source_index)
    return Dataset(options, samples, count, fingerprint.hexdigest())
