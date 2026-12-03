import json

import pytest
from pydantic import ValidationError

from sft_eval.config import Config, DatasetOptions, NaturalnessOptions, load_config
from sft_eval.data import load_dataset, parse_sample
from sft_eval.tokenization import Tokenizer


def test_streaming_sampling_and_content_hash(tmp_path):
    path = tmp_path / "samples.jsonl"
    records = [
        {
            "id": i,
            "messages": [
                {"role": "user", "content": str(i)},
                {"role": "assistant", "content": str(i + 1)},
            ],
        }
        for i in range(100)
    ]
    path.write_text("\n".join(json.dumps(row) for row in records), "utf-8")
    options = DatasetOptions(name="test", path=path, sample_size=8)
    first = load_dataset(options, 42)
    again = load_dataset(options, 42)
    other = load_dataset(options, 43)
    assert first.source_count == 100
    assert len(first.samples) == 8
    assert first.samples == again.samples
    assert first.samples != other.samples
    assert first.sha256 == other.sha256
    assert [s.source_index for s in first.samples] == sorted(s.source_index for s in first.samples)
    assert (
        parse_sample(records[0], 1).content_id
        == parse_sample({**records[0], "id": "different", "reference": "new"}, 2).content_id
    )


def test_invalid_unsampled_row_is_rejected(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"messages":[]}\n', "utf-8")
    with pytest.raises(ValueError, match=r"invalid.jsonl:1"):
        load_dataset(DatasetOptions(name="bad", path=path, sample_fraction=0.0001), 42)


def test_tool_calls_and_text_parts_are_preserved(repository_root):
    dataset = load_dataset(
        DatasetOptions(
            name="demo", path=repository_root / "examples/demo_a.jsonl", messages_only=False
        ),
        42,
    )
    sample = dataset.samples[6]
    assert sample.tools[0]["function"]["name"] == "weather"
    assert '"tool_calls"' in sample.instruction
    assert '"tool_call_id"' in sample.instruction
    assert "Hanoi" in sample.response
    tool_target = parse_sample(
        {
            "messages": [sample.messages[0], sample.messages[1]],
            "tools": sample.tools,
        },
        1,
        messages_only=False,
    )
    assert "weather" in tool_target.response


@pytest.mark.parametrize(
    "record",
    [
        [],
        {"messages": []},
        {"messages": [{"role": "user", "content": "x"}, {"role": "tool", "content": "x"}]},
        {
            "messages": [
                {"role": "user", "content": [{"type": "image_url"}]},
                {"role": "assistant", "content": "x"},
            ]
        },
    ],
)
def test_invalid_schema(record):
    with pytest.raises(ValueError):
        parse_sample(record, 1)


def test_config_validation_and_relative_paths(tmp_path):
    config_path = tmp_path / "settings.yaml"
    config_path.write_text("datasets:\n  - name: demo\n    path: data.jsonl\n", "utf-8")
    config = load_config(config_path)
    assert config.datasets[0].path == tmp_path / "data.jsonl"
    assert config.output_dir == tmp_path / "output"
    with pytest.raises(ValidationError):
        Config(concurency=2)
    with pytest.raises(ValidationError):
        DatasetOptions(name="../unsafe", path="data.jsonl")
    with pytest.raises(ValidationError):
        DatasetOptions(name="demo", path="data.jsonl", sample_size=3, sample_fraction=0.5)
    with pytest.raises(ValidationError):
        NaturalnessOptions(max_context_tokens=4, stride=4)


def test_chat_token_boundary_and_tool_forwarding(sample):
    from sft_eval.config import TokenizerOptions

    tokenizer = object.__new__(Tokenizer)
    tokenizer.options = TokenizerOptions(name="fake")

    class ChatModel:
        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 4, 5]

    tokenizer.model = ChatModel()
    assert tokenizer.split(sample) == ([1, 2, 3, 4, 5], 3)

    class BadChatModel:
        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            return [9] if add_generation_prompt else [1, 2]

    tokenizer.model = BadChatModel()
    with pytest.raises(ValueError, match="generation prefix"):
        tokenizer.split(sample)


def test_template_converts_tool_arguments_without_mutating_records(repository_root):
    from sft_eval.config import TokenizerOptions

    sample = load_dataset(
        DatasetOptions(
            name="tools", path=repository_root / "examples/demo_a.jsonl", messages_only=False
        ),
        42,
    ).samples[6]
    original_hash = sample.content_id
    tokenizer = object.__new__(Tokenizer)
    tokenizer.options = TokenizerOptions(name="test")

    class ToolModel:
        def apply_chat_template(self, messages, *, add_generation_prompt, tools, **kwargs):
            assert tools == sample.tools
            assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Hanoi"}
            return [1, 2] if add_generation_prompt else [1, 2, 3]

    tokenizer.model = ToolModel()
    assert tokenizer.split(sample) == ([1, 2, 3], 2)
    assert sample.content_id == original_hash
    assert isinstance(sample.messages[1]["tool_calls"][0]["function"]["arguments"], str)


def test_real_local_huggingface_tokenizer_without_downloads(tmp_path, sample):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from sft_eval.config import TokenizerOptions

    raw = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "user": 3, "assistant": 4, "5": 5},
            unk_token="[UNK]",
        )
    )
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    fast.chat_template = (
        "{{ bos_token }} {% for m in messages %}{{ m['role'] }} {{ m['content'] }} "
        "{{ eos_token }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    )
    fast.save_pretrained(tmp_path)
    tokenizer = Tokenizer(TokenizerOptions(name=str(tmp_path)))
    ids, boundary = tokenizer.split(sample)
    assert ids[0] == 1
    assert ids[-2:] == [5, 2]
    assert len(ids) - boundary == 2
