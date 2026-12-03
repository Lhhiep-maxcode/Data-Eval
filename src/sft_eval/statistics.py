import math
import sys

import numpy as np
import pandas as pd


def distribution(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "p75": float(np.quantile(values, 0.75)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
    }


def summarize_metric(name: str, rows: list[dict], extra: dict) -> dict:
    frame = pd.DataFrame(rows)
    status = frame.get(f"{name}_status", pd.Series(dtype=str))
    result = {
        "status_counts": {str(key): int(value) for key, value in status.value_counts().items()},
        **extra,
    }
    columns = {
        "correctness": ["score"],
        "alignment": ["score"],
        "context_length": ["instruction_tokens", "response_tokens", "total_tokens"],
        "naturalness": [
            "instruction_perplexity",
            "response_perplexity",
            "instruction_mean_nll",
            "response_mean_nll",
        ],
    }.get(name, [])
    for column in columns:
        result[column] = distribution(frame.get(f"{name}_{column}", pd.Series(dtype=float)))
    if name in {"correctness", "alignment"}:
        scores = frame.get(f"{name}_score", pd.Series(dtype=float)).dropna()
        result["score_distribution"] = {
            str(score): int((scores == score).sum()) for score in range(1, 6)
        }
    if name == "context_length":
        units = frame.get("context_length_unit", pd.Series(dtype=str)).dropna().unique()
        result["unit"] = units[0] if len(units) == 1 else None
    if name == "naturalness":
        for prefix in ("instruction", "response"):
            counts = frame.get(f"naturalness_{prefix}_scored_tokens", pd.Series(dtype=float))
            nll_sums = frame.get(f"naturalness_{prefix}_nll_sum", pd.Series(dtype=float))
            total = int(counts.sum())
            mean_nll = float(nll_sums.sum()) / total if total else None
            result[f"{prefix}_total_scored_tokens"] = total
            result[f"{prefix}_token_weighted_mean_nll"] = mean_nll
            result[f"{prefix}_corpus_perplexity"] = (
                math.exp(mean_nll)
                if mean_nll is not None and mean_nll <= math.log(sys.float_info.max)
                else None
            )
            result[f"{prefix}_corpus_perplexity_overflow"] = (
                mean_nll is not None and mean_nll > math.log(sys.float_info.max)
            )
    errors = frame.get(f"{name}_error", pd.Series(dtype=str)).dropna()
    if len(errors):
        result["errors"] = {str(key): int(value) for key, value in errors.value_counts().items()}
    return result
