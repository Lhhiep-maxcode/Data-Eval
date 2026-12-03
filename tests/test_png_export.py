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


def test_artifacts_export_png_by_default_inside_async_runner(tmp_path, browser_options):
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
        write_artifacts(tmp_path, frame, statistics, browser_options, 42)

    asyncio.run(write())
    html_files = list(tmp_path.rglob("*.html"))
    assert len(html_files) == 3
    for page in html_files:
        width, height = png_size(page.with_suffix(".png"))
        assert width == 800 and height >= 400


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
