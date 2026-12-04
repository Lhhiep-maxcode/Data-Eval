import asyncio
import struct
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from sft_eval.cli import main
from sft_eval.config import ReportOptions
from sft_eval.png_export import _browser_candidates, export_html_to_png, find_html_files
from sft_eval.reporting import write_artifacts
from sft_eval.static_plots import _draw_bars


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 512
    return struct.unpack(">II", data[16:24])


@pytest.fixture
def browser_options():
    playwright = pytest.importorskip("playwright.async_api")

    async def check():
        async with playwright.async_playwright() as instance:
            return _browser_candidates(ReportOptions(), instance.chromium.executable_path)

    candidates = asyncio.run(check())
    if candidates == [None]:
        pytest.skip("PNG integration requires Chrome or 'python -m playwright install chromium'")
    return ReportOptions(png_width=800, png_height=400)


def test_find_html_recursively_and_reject_conflicting_targets(tmp_path):
    (tmp_path / "nested").mkdir()
    page = tmp_path / "nested/report.html"
    page.write_text("<h1>Report</h1>", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"unrelated")
    assert find_html_files([tmp_path, page]) == [page.resolve()]
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no HTML"):
        find_html_files([tmp_path / "empty"])
    page.with_suffix(".htm").write_text("<h1>Another page</h1>", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting"):
        find_html_files([tmp_path])


def test_convert_existing_pages_and_native_webgl_plot(tmp_path, browser_options):
    figures = tmp_path / "figures"
    figures.mkdir()
    go.Figure(go.Scattergl(x=[1, 2, 3], y=[2, 4, 3])).write_html(
        figures / "chart with spaces.html", include_plotlyjs="directory"
    )
    (tmp_path / "report.html").write_text(
        '<!doctype html><h1>Full report</h1><div style="height:1200px">Samples</div>',
        encoding="utf-8",
    )
    assert (
        main(
            [
                "export-png",
                str(tmp_path),
                "--width",
                "800",
                "--height",
                "400",
                "--scale",
                "2",
            ]
        )
        == 0
    )
    assert png_size(figures / "chart with spaces.png") == (1600, 800)
    width, height = png_size(tmp_path / "report.png")
    assert width == 1600 and height > 2400
    assert (tmp_path / "report.html").exists()


def test_artifacts_export_png_by_default_without_browser(tmp_path, monkeypatch):
    def no_browser(*args, **kwargs):
        raise AssertionError("default chart PNG export must not launch a browser")

    monkeypatch.setattr("sft_eval.reporting.export_html_to_png", no_browser)
    frame = pd.DataFrame(
        {
            "dataset": ["demo"],
            "sample_id": ["demo:1"],
            "response": ["Answer"],
            "correctness_score": [4],
            "correctness_status": ["ok"],
        }
    )
    statistics = {
        "datasets": {
            "demo": {
                "metrics": {
                    "correctness": {
                        "status_counts": {"ok": 1},
                        "score": {"mean": 4},
                    }
                }
            }
        }
    }

    async def write():
        write_artifacts(
            tmp_path, frame, statistics, ReportOptions(png_width=800, png_height=400), 42
        )

    asyncio.run(write())
    html_files = list(tmp_path.rglob("*.html"))
    assert html_files == [tmp_path / "report.html"]
    assert not (tmp_path / "report.png").exists()
    images = list((tmp_path / "figures").glob("*.png"))
    assert len(images) == 2
    for image in images:
        assert png_size(image) == (800, 400)


def test_png_only_render_recovers_saved_results_without_evaluation(tmp_path, monkeypatch):
    def no_evaluation(*args, **kwargs):
        raise AssertionError("render must reuse saved scores without running evaluation")

    monkeypatch.setattr("sft_eval.cli.evaluate", no_evaluation)
    source = tmp_path / "saved"
    source.mkdir()
    frame = pd.DataFrame(
        {
            "dataset": ["demo"],
            "sample_id": ["demo:1"],
            "response": ["Answer"],
            "correctness_score": [4],
        }
    )
    statistics = {
        "run": {"seed": 42},
        "datasets": {"demo": {"metrics": {"correctness": {"score": {"mean": 4}}}}},
    }
    frame.to_parquet(source / "sample_scores.parquet", index=False)
    import json

    (source / "statistics.json").write_text(json.dumps(statistics), encoding="utf-8")
    before = (source / "sample_scores.parquet").read_bytes()
    output = tmp_path / "png_only"
    assert main(["render", str(source), "--output", str(output), "--png-only"]) == 0
    assert not list(output.rglob("*.html"))
    assert len(list((output / "figures").glob("*.png"))) == 2
    assert (source / "sample_scores.parquet").read_bytes() == before
    pd.testing.assert_frame_equal(frame, pd.read_parquet(output / "sample_scores.parquet"))
    assert json.loads((output / "statistics.json").read_text("utf-8")) == statistics


def test_missing_browser_only_warns_for_optional_report_screenshot(tmp_path, monkeypatch, caplog):
    def missing_browser(*args, **kwargs):
        raise RuntimeError("Chrome is not installed")

    monkeypatch.setattr("sft_eval.reporting.export_html_to_png", missing_browser)
    frame = pd.DataFrame({"dataset": ["demo"], "sample_id": ["1"], "correctness_score": [4]})
    statistics = {"datasets": {"demo": {"metrics": {"correctness": {}}}}}
    options = ReportOptions(export_report_png=True, png_width=800, png_height=400)
    write_artifacts(tmp_path, frame, statistics, options, 42)
    assert (tmp_path / "report.html").exists()
    assert (tmp_path / "statistics.json").exists()
    assert (tmp_path / "sample_scores.parquet").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 2
    assert "Chrome is not installed" in (tmp_path / "report_png_error.txt").read_text("utf-8")
    assert "WARNING" in caplog.text


def test_render_comparison_restores_per_dataset_outputs(tmp_path):
    import json

    source = tmp_path / "saved"
    source.mkdir()
    pd.DataFrame(
        {"dataset": ["a", "b"], "sample_id": ["a:1", "b:1"], "correctness_score": [3, 5]}
    ).to_parquet(source / "sample_scores.parquet", index=False)
    statistics = {"datasets": {name: {"metrics": {"correctness": {}}} for name in ("a", "b")}}
    (source / "statistics.json").write_text(json.dumps(statistics), encoding="utf-8")
    output = tmp_path / "rendered"
    assert main(["render", str(source), "--output", str(output), "--png-only"]) == 0
    assert len(list(output.rglob("*.png"))) == 6
    assert not list(output.rglob("*.html"))
    for name in ("a", "b"):
        directory = output / "datasets" / name
        assert len(list((directory / "figures").glob("*.png"))) == 2
        assert set(json.loads((directory / "statistics.json").read_text("utf-8"))["datasets"]) == {
            name
        }


def test_all_metric_charts_render_directly_to_png(tmp_path):
    frame = pd.DataFrame(
        {
            "dataset": ["a", "a", "b", "b"],
            "sample_id": ["1", "2", "3", "4"],
            "correctness_score": [3, 4, 4, 5],
            "alignment_score": [4, 5, 3, 4],
            "context_length_unit": ["tokens"] * 4,
            "context_length_instruction_tokens": [5, 10, 15, 20],
            "context_length_response_tokens": [2, 3, 4, 5],
            "context_length_total_tokens": [7, 13, 19, 25],
            "naturalness_instruction_perplexity": [2.0, 3.0, 4.0, 5.0],
            "naturalness_response_perplexity": [1.5, 2.5, 3.5, 4.5],
            "diversity_space_id": ["shared"] * 4,
            "diversity_cluster": [0, 1, 0, 1],
            "diversity_umap_x": [1.0, 2.0, 3.0, 4.0],
            "diversity_umap_y": [1.5, 0.5, 2.5, 3.5],
        }
    )
    statistics = {
        "datasets": {
            name: {
                "metrics": {
                    "diversity": {"normalized_cluster_entropy": 1.0},
                    "redundancy": {
                        "exact_duplicate_rate": 0.0,
                        "near_duplicate_rate": 0.0,
                        "combined_duplicate_rate": 0.0,
                    },
                }
            }
            for name in ("a", "b")
        }
    }
    write_artifacts(
        tmp_path,
        frame,
        statistics,
        ReportOptions(export_html=False, png_width=800, png_height=600, png_scale=1.5),
        42,
    )
    images = list((tmp_path / "figures").glob("*.png"))
    assert len(images) == 18
    assert not list(tmp_path.rglob("*.html"))
    for image in images:
        assert png_size(image) == (1200, 900)


def test_grouped_bar_export_preserves_counts_and_category_alignment():
    from matplotlib.figure import Figure

    figure = go.Figure(
        [
            go.Bar(x=["a", "b"], y=[10, 20], name="first"),
            go.Bar(x=["a", "c"], y=[5, 6], name="second"),
        ]
    )
    figure.update_layout(barmode="group")
    axis = Figure().subplots()
    _draw_bars(axis, figure.data, figure.layout)
    assert [patch.get_height() for patch in axis.patches] == [10, 20, 5, 6]
    assert [label.get_text() for label in axis.get_xticklabels()] == ["a", "b", "c"]


def test_broken_chart_fails_explicitly_and_other_pages_still_convert(tmp_path, browser_options):
    broken = tmp_path / "broken.html"
    broken.write_text('<div class="plotly-graph-div"></div>', encoding="utf-8")
    good = tmp_path / "good.html"
    good.write_text("<h1>Valid report</h1>", encoding="utf-8")
    options = browser_options.model_copy(update={"png_timeout": 1})
    with pytest.raises(RuntimeError, match="1 of 2 files; 1 converted successfully"):
        export_html_to_png([tmp_path], options)
    assert not broken.with_suffix(".png").exists()
    png_size(good.with_suffix(".png"))
