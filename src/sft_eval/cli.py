from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

import pandas as pd

from .config import METRICS, DatasetOptions, ReportOptions, load_config
from .png_export import export_html_to_png
from .reporting import write_artifacts
from .runner import evaluate, has_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate SFT datasets with independent metrics.")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="Evaluate one or more JSONL datasets")
    evaluation.add_argument("--config", type=Path, required=True)
    evaluation.add_argument("--dataset", action="append", metavar="NAME=PATH")
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--sample-size", type=int)
    evaluation.add_argument("--seed", type=int)
    evaluation.add_argument("--only", nargs="+", choices=METRICS)
    evaluation.add_argument("--no-cache", action="store_true")
    evaluation_formats = evaluation.add_mutually_exclusive_group()
    evaluation_formats.add_argument("--no-png", action="store_true", help="Skip PNG exports")
    evaluation_formats.add_argument(
        "--png-only", action="store_true", help="Save PNGs without HTML"
    )
    evaluation.add_argument("--processes", type=int, help="Number of sample evaluation processes")
    evaluation.add_argument("--process-batch-size", type=int, help="Samples per process task")
    comparison = commands.add_parser("compare", help="Compare saved evaluation output directories")
    comparison.add_argument("inputs", nargs="+", type=Path)
    comparison.add_argument("--output", required=True, type=Path)
    comparison_formats = comparison.add_mutually_exclusive_group()
    comparison_formats.add_argument("--no-png", action="store_true", help="Skip PNG exports")
    comparison_formats.add_argument(
        "--png-only", action="store_true", help="Save PNGs without HTML"
    )
    rendering = commands.add_parser(
        "render",
        help="Rebuild browser-free chart PNGs/reports from saved results; no model requests",
    )
    rendering.add_argument("input", type=Path, help="Directory with saved Parquet and statistics")
    rendering.add_argument("--output", type=Path, help="Defaults to the input directory")
    rendering.add_argument("--config", type=Path, help="Optional report settings from YAML")
    rendering.add_argument("--png-only", action="store_true", help="Save chart PNGs without HTML")
    png = commands.add_parser("export-png", help="Convert existing HTML files/directories to PNG")
    png.add_argument("inputs", nargs="+", type=Path)
    png.add_argument("--width", type=int, default=1400)
    png.add_argument("--height", type=int, default=800)
    png.add_argument("--scale", type=float, default=1)
    png.add_argument("--browser-path", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "render":
            source = args.input.resolve()
            statistics = json.loads((source / "statistics.json").read_text("utf-8"))
            frame = pd.read_parquet(source / "sample_scores.parquet")
            options = load_config(args.config).report if args.config else ReportOptions()
            if args.png_only:
                options = options.model_copy(
                    update={
                        "export_png": True,
                        "export_html": False,
                        "export_figure_html": False,
                        "export_report_png": False,
                    }
                )
            output = args.output.resolve() if args.output else source
            seed = statistics.get("run", {}).get("seed", 42)
            if len(statistics["datasets"]) > 1:
                for name, dataset_statistics in statistics["datasets"].items():
                    # Reuse the existing validated dataset-name rule before writing paths.
                    DatasetOptions(name=name, path=source)
                    write_artifacts(
                        output / "datasets" / name,
                        frame[frame["dataset"] == name],
                        {**statistics, "datasets": {name: dataset_statistics}},
                        options,
                        seed,
                    )
            write_artifacts(
                output,
                frame,
                statistics,
                options,
                seed,
            )
            print(f"Artifacts saved: {output}")
            return 0
        if args.command == "export-png":
            options = ReportOptions(
                png_width=args.width,
                png_height=args.height,
                png_scale=args.scale,
                browser_path=args.browser_path.resolve() if args.browser_path else None,
            )
            converted = export_html_to_png(args.inputs, options)
            print(f"Converted {len(converted)} HTML files to PNG beside their source files.")
            return 0
        if args.command == "evaluate":
            config = load_config(args.config)
            if args.dataset:
                datasets = []
                for value in args.dataset:
                    name, separator, path = value.partition("=")
                    if not separator:
                        raise ValueError("--dataset requires NAME=PATH")
                    datasets.append(DatasetOptions(name=name, path=Path(path).resolve()))
                config.datasets = datasets
            if args.output:
                config.output_dir = args.output.resolve()
            if args.seed is not None:
                config.seed = args.seed
            if args.processes is not None:
                config.processes = args.processes
            if args.process_batch_size is not None:
                config.process_batch_size = args.process_batch_size
            if args.only:
                config.metrics = args.only
            if args.no_cache:
                config.cache.enabled = False
            if args.no_png:
                config.report.export_png = False
                config.report.export_report_png = False
            if args.png_only:
                config.report.export_png = True
                config.report.export_html = False
                config.report.export_figure_html = False
                config.report.export_report_png = False
            if args.sample_size is not None:
                for dataset in config.datasets:
                    dataset.sample_size = args.sample_size
                    dataset.sample_fraction = None
            # Revalidate values set by CLI; assignment itself intentionally remains lightweight.
            config = type(config).model_validate(config.model_dump())
            statistics = asyncio.run(evaluate(config))
            output = config.output_dir
        else:
            frames = []
            statistics = {"schema_version": 1, "run": {"comparison_sources": []}, "datasets": {}}
            for directory in args.inputs:
                source = json.loads((directory / "statistics.json").read_text("utf-8"))
                duplicates = set(statistics["datasets"]) & set(source["datasets"])
                if duplicates:
                    raise ValueError(
                        f"comparison requires unique dataset names: {sorted(duplicates)}"
                    )
                statistics["datasets"].update(source["datasets"])
                statistics["run"]["comparison_sources"].append(source.get("run", {}))
                frames.append(pd.read_parquet(directory / "sample_scores.parquet"))
            output = args.output.resolve()
            if output in {directory.resolve() for directory in args.inputs}:
                raise ValueError("comparison output must differ from input directories")
            write_artifacts(
                output,
                pd.concat(frames, ignore_index=True),
                statistics,
                ReportOptions(
                    export_png=args.png_only or not args.no_png, export_html=not args.png_only
                ),
                42,
            )
        print(f"Artifacts saved: {output}")
        if has_errors(statistics):
            print("Some metrics failed; inspect *_status / *_error and statistics.json.")
            return 2
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Successful cached results will be reused on the next run.")
        return 130
    except Exception as exc:
        logging.error("%s: %s", type(exc).__name__, exc)
        return 1
