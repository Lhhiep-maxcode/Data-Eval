from __future__ import annotations

import copy
import json

from .config import TokenizerOptions
from .data import Sample


class Tokenizer:
    def __init__(self, options: TokenizerOptions):
        self.options = options
        self.model = None
        if options.backend == "huggingface":
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("install sft-data-eval[hf] for Hugging Face tokenizers") from exc
            self.model = AutoTokenizer.from_pretrained(
                options.name, revision=options.revision, trust_remote_code=options.trust_remote_code
            )

    def encode(self, text: str) -> list[int]:
        if self.model is None:
            return list(text.encode("utf-8"))
        return self.model.encode(text, add_special_tokens=False)

    def split(self, sample: Sample) -> tuple[list[int], int]:
        """Return full training sequence and the response boundary in that exact sequence."""
        if self.options.use_chat_template:
            kwargs = dict(self.options.chat_template_kwargs)
            kwargs.update(tokenize=True, return_dict=False, return_tensors=None)
            if sample.tools:
                kwargs["tools"] = sample.tools
            messages = []
            for original in sample.messages:
                message = copy.deepcopy(original)
                if isinstance(message.get("content"), list):
                    message["content"] = "".join(part["text"] for part in message["content"])
                # Transformers' standard tool templates expect argument objects; OpenAI
                # records store them as JSON strings. Adapt only the rendering copy.
                for tool_call in message.get("tool_calls", []):
                    function = tool_call.get("function", {})
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        try:
                            parsed = json.loads(arguments)
                        except ValueError:
                            continue
                        if isinstance(parsed, dict):
                            function["arguments"] = parsed
                messages.append(message)
            prefix = self.model.apply_chat_template(
                messages[:-1], add_generation_prompt=True, **kwargs
            )
            full = self.model.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
            if full[: len(prefix)] != prefix:
                raise ValueError(
                    "chat template does not preserve the generation prefix; adjust "
                    "chat_template_kwargs or set use_chat_template: false"
                )
            return list(full), len(prefix)
        # Separate tokenization defines an exact boundary, even for BPE merge boundaries.
        prefix = self.encode(sample.instruction + "\n\nASSISTANT:\n")
        suffix = self.encode(sample.response)
        if self.model is not None and self.model.bos_token_id is not None:
            prefix = [self.model.bos_token_id] + prefix
        return prefix + suffix, len(prefix)

    def independent_response(self, response_ids: list[int]) -> list[int]:
        if self.model is not None and self.model.bos_token_id is not None:
            return [self.model.bos_token_id] + response_ids
        return response_ids
