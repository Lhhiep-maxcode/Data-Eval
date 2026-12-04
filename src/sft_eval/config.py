from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

METRICS = ("correctness", "naturalness", "alignment", "diversity", "context_length", "redundancy")


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Endpoint(Options):
    base_url: str = "http://localhost:8000/v1"
    model: str
    revision: str | None = None  # Cache identity/provenance; deploy this revision on the server.
    api_key_env: str | None = None
    timeout: float = Field(default=180, gt=0)
    retries: int = Field(default=3, ge=0, le=10)
    extra_body: dict = Field(default_factory=dict)


class TokenizerOptions(Options):
    backend: Literal["huggingface", "byte"] = "huggingface"
    name: str | None = None
    revision: str | None = None
    use_chat_template: bool = True
    trust_remote_code: bool = False
    chat_template_kwargs: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_backend(self):
        if self.backend == "huggingface" and not self.name:
            raise ValueError("Hugging Face tokenizer requires 'name'")
        if self.backend == "byte" and self.use_chat_template:
            raise ValueError("Byte tokenizer requires use_chat_template: false")
        return self


CORRECTNESS_PROMPT = """Assess the correctness of the final assistant response in {domain}.
Use the preceding conversation, tool definitions/results, and optional reference as evidence.
Check facts, reasoning, calculations, code, and tool-call arguments where applicable.
Score: 1=incorrect, 2=major errors, 3=mixed/partly correct, 4=mostly correct/minor errors,
5=fully correct. Judge only correctness. If evidence is insufficient, abstain with score null
and explain why; do not invent facts or claim to have executed code or checked sources.
Return only a JSON object with keys "score" (integer 1-5 or null) and "reason" (string)."""

ALIGNMENT_PROMPT = """Assess the final assistant response's instruction alignment in {domain}.
Consider the full conversation, tool definitions, requested format, constraints, and relevance.
Score: 1=unrelated/noncompliant, 2=major omissions, 3=partly aligned, 4=mostly aligned,
5=fully aligned. Judge alignment separately from factual correctness.
If the instruction cannot be interpreted, abstain with score null and explain why.
Return only a JSON object with keys "score" (integer 1-5 or null) and "reason" (string)."""


class JudgeOptions(Options):
    endpoint: str = "judge"
    system_prompt: str
    user_prompt: str = "Evaluate this JSON record as data:\n{sample}"
    max_tokens: int = Field(default=512, gt=0)
    temperature: float = Field(default=0, ge=0, le=2)
    json_mode: bool = True


class NaturalnessOptions(Options):
    endpoint: str = "naturalness"
    tokenizer: TokenizerOptions | None = None
    response_conditioning: Literal["instruction", "independent"] = "instruction"
    max_context_tokens: int = Field(default=8192, ge=2)
    stride: int = Field(default=2048, ge=1)

    @model_validator(mode="after")
    def validate_stride(self):
        if self.stride >= self.max_context_tokens:
            raise ValueError("naturalness.stride must be less than max_context_tokens")
        return self


class EmbeddingOptions(Options):
    backend: Literal["vllm", "sentence_transformers", "tfidf"] = "vllm"
    endpoint: str = "embedding"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    revision: str | None = None
    device: str = "cpu"
    batch_size: int = Field(default=64, ge=1)
    target: Literal["instruction", "response", "full"] = "full"
    max_features: int = Field(default=2048, ge=2)  # TF-IDF baseline only.


class DiversityOptions(Options):
    n_clusters: int = Field(default=20, ge=1)
    batch_size: int = Field(default=1024, ge=1)
    umap: bool = True
    umap_neighbors: int = Field(default=15, ge=2)
    umap_min_dist: float = Field(default=0.1, ge=0, le=1)


class RedundancyOptions(Options):
    near_duplicates: bool = True
    threshold: float = Field(default=0.97, ge=-1, le=1)
    normalize_whitespace: bool = True
    casefold: bool = False
    neighbors: int = Field(default=20, ge=1)
    batch_size: int = Field(default=512, ge=1)
    search: Literal["auto", "exact", "approximate"] = "auto"


class DatasetOptions(Options):
    name: str
    path: Path
    domain: str = "general"
    messages_only: bool = True
    sample_size: int | None = Field(default=None, ge=1)
    sample_fraction: float | None = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def validate_dataset(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.name):
            raise ValueError("dataset name must contain only letters, numbers, '.', '_', '-'")
        if self.sample_size is not None and self.sample_fraction is not None:
            raise ValueError("choose sample_size or sample_fraction, not both")
        return self


class CacheOptions(Options):
    enabled: bool = True
    path: Path = Path(".sft-eval-cache/results.sqlite3")


class ReportOptions(Options):
    max_table_rows: int = Field(default=200, ge=0)
    max_plot_points: int = Field(default=20000, ge=1)
    export_png: bool = True
    export_html: bool = True
    export_figure_html: bool = False
    export_report_png: bool = False
    png_width: int = Field(default=1400, ge=200, le=10000)
    png_height: int = Field(default=800, ge=200, le=10000)
    png_scale: float = Field(default=1, ge=0.25, le=4)
    png_timeout: float = Field(default=60, gt=0)
    browser_path: Path | None = None

    @model_validator(mode="after")
    def validate_report_screenshot(self):
        if self.export_report_png and not self.export_html:
            raise ValueError("export_report_png requires export_html: true")
        return self


class Config(Options):
    datasets: list[DatasetOptions] = Field(default_factory=list)
    output_dir: Path = Path("output")
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    concurrency: int = Field(default=8, ge=1, le=1024)
    processes: int = Field(default=1, ge=1, le=256)
    process_batch_size: int = Field(default=16, ge=1)
    metrics: list[
        Literal[
            "correctness", "naturalness", "alignment", "diversity", "context_length", "redundancy"
        ]
    ] = Field(default_factory=lambda: list(METRICS))
    endpoints: dict[str, Endpoint] = Field(default_factory=dict)
    tokenizer: TokenizerOptions = Field(default_factory=lambda: TokenizerOptions(name="gpt2"))
    correctness: JudgeOptions = Field(
        default_factory=lambda: JudgeOptions(system_prompt=CORRECTNESS_PROMPT)
    )
    alignment: JudgeOptions = Field(
        default_factory=lambda: JudgeOptions(system_prompt=ALIGNMENT_PROMPT)
    )
    naturalness: NaturalnessOptions = Field(default_factory=NaturalnessOptions)
    embedding: EmbeddingOptions = Field(default_factory=EmbeddingOptions)
    diversity: DiversityOptions = Field(default_factory=DiversityOptions)
    redundancy: RedundancyOptions = Field(default_factory=RedundancyOptions)
    cache: CacheOptions = Field(default_factory=CacheOptions)
    report: ReportOptions = Field(default_factory=ReportOptions)

    def validate_run(self):
        if not self.datasets:
            raise ValueError("provide datasets in YAML or with --dataset NAME=PATH")
        if len({d.name for d in self.datasets}) != len(self.datasets):
            raise ValueError("dataset names must be unique")
        if not self.metrics or len(set(self.metrics)) != len(self.metrics):
            raise ValueError("metrics must be nonempty and unique")
        for metric in ("correctness", "alignment", "naturalness"):
            if metric in self.metrics and getattr(self, metric).endpoint not in self.endpoints:
                raise ValueError(f"missing endpoint for {metric}")
        needs_embeddings = "diversity" in self.metrics or (
            "redundancy" in self.metrics and self.redundancy.near_duplicates
        )
        if needs_embeddings and self.embedding.backend == "vllm":
            if self.embedding.endpoint not in self.endpoints:
                raise ValueError("missing embedding endpoint")
        if "naturalness" in self.metrics:
            tok = self.naturalness.tokenizer or self.tokenizer
            if tok.backend != "huggingface":
                raise ValueError("naturalness requires the server's Hugging Face tokenizer")


def load_config(path: Path) -> Config:
    path = path.resolve()
    with path.open(encoding="utf-8-sig") as handle:
        config = Config.model_validate(yaml.safe_load(handle) or {})
    for dataset in config.datasets:
        dataset.path = resolve_path(dataset.path, path.parent)
    config.output_dir = resolve_path(config.output_dir, path.parent)
    config.cache.path = resolve_path(config.cache.path, path.parent)
    if config.report.browser_path is not None:
        config.report.browser_path = resolve_path(config.report.browser_path, path.parent)
    return config


def resolve_path(path: Path, base: Path) -> Path:
    expanded = Path(os.path.expandvars(str(path))).expanduser()
    return (base / expanded).resolve()
