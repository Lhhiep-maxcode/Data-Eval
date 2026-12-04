from __future__ import annotations

import html
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from .config import ReportOptions
from .png_export import export_html_to_png
from .static_plots import write_figure_png

log = logging.getLogger(__name__)


def build_figures(frame: pd.DataFrame, statistics: dict, options: ReportOptions, seed: int):
    plots = []
    plotted = frame.sample(min(len(frame), options.max_plot_points), random_state=seed)
    for metric in ("correctness", "alignment"):
        column = f"{metric}_score"
        if column not in frame or frame[column].dropna().empty:
            continue
        counts = frame.groupby(["dataset", column]).size().reset_index(name="count")
        plots.append(
            (
                metric + "_scores",
                px.bar(
                    counts,
                    x=column,
                    y="count",
                    color="dataset",
                    barmode="group",
                    title=f"{metric.title()} judge scores (1–5)",
                ),
            )
        )
        plots.append(
            (
                metric + "_box",
                px.box(
                    plotted,
                    x="dataset",
                    y=column,
                    color="dataset",
                    points=False,
                    title=f"{metric.title()} score distribution",
                ),
            )
        )
    for prefix, suffix in (("context_length", "tokens"), ("naturalness", "perplexity")):
        for part in ("instruction", "response", "total"):
            column = f"{prefix}_{part}_{suffix}"
            if column not in frame:
                continue
            partitions = [("tokens", frame)]
            if prefix == "context_length":
                partitions = list(frame.groupby("context_length_unit", dropna=True))
            for unit, partition in partitions:
                values = pd.to_numeric(partition[column], errors="coerce")
                finite = values[np.isfinite(values)]
                if finite.empty:
                    continue
                edges = np.histogram_bin_edges(finite, bins=min(50, max(1, len(finite))))
                figure = go.Figure()
                for name, subset in partition.groupby("dataset"):
                    numeric = pd.to_numeric(subset[column], errors="coerce").dropna()
                    counts, _ = np.histogram(numeric[np.isfinite(numeric)], bins=edges)
                    figure.add_bar(
                        x=(edges[:-1] + edges[1:]) / 2,
                        y=counts,
                        width=np.diff(edges),
                        name=name,
                    )
                label = f"{part.title()} {unit if prefix == 'context_length' else suffix}"
                figure.update_layout(title=label, xaxis_title=label, yaxis_title="Samples")
                plots.append((f"{column}_{unit}_histogram", figure))
                subset = plotted[plotted["dataset"].isin(partition["dataset"].unique())]
                plots.append(
                    (
                        f"{column}_{unit}_box",
                        px.box(
                            subset,
                            x="dataset",
                            y=column,
                            color="dataset",
                            points=False,
                            title=label,
                        ),
                    )
                )
    # Cluster IDs and UMAP coordinates are meaningful only within the same fitted space.
    if "diversity_space_id" in frame:
        spaces = frame.groupby("diversity_space_id", dropna=True)
        for space_id, partition in spaces:
            suffix = str(space_id)[:10]
            if "diversity_cluster" in partition:
                counts = partition.groupby(["dataset", "diversity_cluster"]).size()
                counts = counts.reset_index(name="count")
                plots.append(
                    (
                        f"clusters_{suffix}",
                        px.bar(
                            counts,
                            x="diversity_cluster",
                            y="count",
                            color="dataset",
                            barmode="group",
                            title=f"Cluster distribution · space {suffix}",
                        ),
                    )
                )
            if {"diversity_umap_x", "diversity_umap_y"} <= set(partition):
                points = partition.dropna(subset=["diversity_umap_x", "diversity_umap_y"])
                if len(points):
                    points = points.sample(
                        min(len(points), options.max_plot_points), random_state=seed
                    )
                    points = points.assign(cluster=points["diversity_cluster"].astype(str))
                    plots.append(
                        (
                            f"umap_{suffix}",
                            px.scatter(
                                points,
                                x="diversity_umap_x",
                                y="diversity_umap_y",
                                color="cluster",
                                symbol="dataset",
                                hover_data=["dataset", "sample_id"],
                                title=f"UMAP · shared space {suffix}",
                                opacity=0.7,
                            ),
                        )
                    )
    redundancy = []
    entropy = []
    for name, dataset in statistics["datasets"].items():
        metrics = dataset["metrics"]
        for field in ("exact_duplicate_rate", "near_duplicate_rate", "combined_duplicate_rate"):
            value = metrics.get("redundancy", {}).get(field)
            if value is not None:
                redundancy.append({"dataset": name, "rate": value, "kind": field})
        value = metrics.get("diversity", {}).get("normalized_cluster_entropy")
        if value is not None:
            entropy.append({"dataset": name, "entropy": value})
    if redundancy:
        plots.append(
            (
                "duplication_rates",
                px.bar(
                    pd.DataFrame(redundancy),
                    x="dataset",
                    y="rate",
                    color="kind",
                    barmode="group",
                    title="Duplication rates (exact, additional near, combined)",
                    range_y=[0, 1],
                ),
            )
        )
    if entropy:
        plots.append(
            (
                "cluster_entropy",
                px.bar(
                    pd.DataFrame(entropy),
                    x="dataset",
                    y="entropy",
                    range_y=[0, 1],
                    title="Normalized cluster entropy · inspect fit scope before comparing runs",
                ),
            )
        )
    return plots


def write_artifacts(
    output: Path,
    frame: pd.DataFrame,
    statistics: dict,
    options: ReportOptions,
    seed: int,
):
    output.mkdir(parents=True, exist_ok=True)
    figures_dir = output / "figures"
    figures_dir.mkdir(exist_ok=True)
    # Replace complete files so interruption never leaves a partially written final artifact.
    parquet_tmp = output / "sample_scores.parquet.tmp"
    frame.to_parquet(parquet_tmp, index=False)
    parquet_tmp.replace(output / "sample_scores.parquet")
    json_tmp = output / "statistics.json.tmp"
    json_tmp.write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False, allow_nan=False), "utf-8"
    )
    json_tmp.replace(output / "statistics.json")
    plots = build_figures(frame, statistics, options, seed)
    fragments = []
    for index, (name, figure) in enumerate(plots):
        figure.update_layout(template="plotly_white", margin=dict(l=45, r=30, t=65, b=45))
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        if options.export_png:
            log.info("Saving PNG: %s", figures_dir / f"{safe_name}.png")
            write_figure_png(figure, figures_dir / f"{safe_name}.png", options)
        if options.export_figure_html:
            pio.write_html(figure, figures_dir / f"{safe_name}.html", include_plotlyjs="directory")
        if options.export_html:
            fragments.append(
                pio.to_html(
                    figure,
                    full_html=False,
                    include_plotlyjs=True if index == 0 else False,
                    config={"responsive": True, "displaylogo": False},
                )
            )
    if options.export_html:
        _write_html_report(output, frame, statistics, options, fragments)
    if options.export_report_png:
        error_path = output / "report_png_error.txt"
        try:
            export_html_to_png([output / "report.html"], options)
            error_path.unlink(missing_ok=True)
        except Exception as exc:
            message = (
                f"Optional report.png screenshot failed: {exc}. "
                "Chart PNGs, HTML report, and evaluation results have been saved."
            )
            error_path.write_text(message, encoding="utf-8")
            log.warning("%s", message)


def _write_html_report(output, frame, statistics, options, fragments):
    columns = [
        c
        for c in frame
        if c in {"dataset", "sample_id", "response"}
        or c.endswith(
            (
                "_score",
                "_status",
                "_perplexity",
                "_total_tokens",
                "_is_exact_duplicate",
                "_is_near_duplicate",
                "_reason",
                "_error",
            )
        )
    ]
    preview = frame[columns].head(options.max_table_rows).copy()
    for column in preview:
        if preview[column].dtype == object:
            preview[column] = preview[column].map(
                lambda value: str(value)[:500] if value is not None else ""
            )
    table = preview.to_html(index=False, escape=True, table_id="samples", border=0)
    summary_rows = []
    for name, dataset in statistics["datasets"].items():
        for metric, values in dataset["metrics"].items():
            displayed = {}
            if metric in {"correctness", "alignment"}:
                displayed["mean score"] = values.get("score", {}).get("mean")
            elif metric == "naturalness":
                for part in ("instruction", "response"):
                    displayed[f"{part} corpus perplexity"] = values.get(f"{part}_corpus_perplexity")
            elif metric == "context_length":
                displayed[f"mean sequence length ({values.get('unit', 'tokens')})"] = values.get(
                    "total_tokens", {}
                ).get("mean")
            elif metric == "diversity":
                displayed["normalized cluster entropy"] = values.get("normalized_cluster_entropy")
            elif metric == "redundancy":
                for kind in ("exact", "near", "combined"):
                    displayed[f"{kind} duplicate rate"] = values.get(f"{kind}_duplicate_rate")
            description = "; ".join(
                f"{key}: {value:.4g}" if value is not None else f"{key}: unavailable"
                for key, value in displayed.items()
            )
            summary_rows.append(
                {
                    "dataset": name,
                    "metric": metric,
                    "statistics": description,
                    "sample status counts": json.dumps(values.get("status_counts", {})),
                }
            )
    summary = pd.DataFrame(summary_rows).to_html(index=False, escape=True, border=0)
    document = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SFT dataset evaluation</title>
<style>body{font:15px system-ui,sans-serif;margin:30px auto;max-width:1400px;padding:0 20px;
color:#182435;background:#f8fafc}h1,h2{color:#12364b}section{background:white;padding:18px;
margin:20px 0;border-radius:12px;overflow:auto}table{border-collapse:collapse;width:100%}
td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left;max-width:380px;
overflow-wrap:anywhere}
pre{white-space:pre-wrap}input{padding:10px;width:280px}.plots>div{margin-bottom:20px}</style></head>
<body><h1>SFT dataset evaluation</h1><p>Metrics are reported independently; there is no combined
quality score. Judge scores are model assessments. Perplexity measures model likelihood.
TF-IDF, when configured, is a lexical baseline. Redundancy is measured within each selected
dataset. Cluster/UMAP plots are grouped by fitted space; separate runs can have different spaces,
models, prompts, sampling, or token units. Inspect provenance before comparing their values.</p>
"""
    document += f"<section><h2>Metric coverage</h2>{summary}</section>"
    document += f'<section class="plots"><h2>Distributions</h2>{"".join(fragments)}</section>'
    document += (
        f"<section><h2>Sample browser</h2><p>First {len(preview)} of {len(frame)} samples. "
        f"Box/scatter plots use at most {options.max_plot_points} seeded points; histograms use "
        "all samples. Full text and all scores are in sample_scores.parquet.</p>"
        '<input id="filter" placeholder="Filter displayed samples" aria-label="Filter samples">'
        + table
        + "</section>"
    )
    document += (
        "<section><details><summary>Statistics and provenance</summary><pre>"
        + html.escape(json.dumps(statistics, indent=2, ensure_ascii=False, allow_nan=False))
        + "</pre></details></section>"
    )
    document += """<script>document.getElementById('filter').addEventListener('input',function(){
const query=this.value.toLowerCase();document.querySelectorAll('#samples tbody tr').forEach(
row=>{row.style.display=row.textContent.toLowerCase().includes(query)?'':'none';});});
</script></body></html>"""
    report_tmp = output / "report.html.tmp"
    report_tmp.write_text(document, encoding="utf-8")
    report_tmp.replace(output / "report.html")
