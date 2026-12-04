"""Render local evaluation HTML as chart PNGs or full-page report PNGs."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import ReportOptions

log = logging.getLogger(__name__)


def find_html_files(inputs: list[Path]) -> list[Path]:
    files = set()
    for path in inputs:
        path = path.resolve()
        if path.is_dir():
            files.update(
                item.resolve()
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in {".html", ".htm"}
            )
        elif path.is_file() and path.suffix.lower() in {".html", ".htm"}:
            files.add(path)
        else:
            raise ValueError(f"expected an HTML file or directory: {path}")
    if not files:
        raise ValueError("no HTML files found")
    # Avoid replacing the same PNG with two different source pages.
    targets = [path.with_suffix(".png") for path in files]
    if len(set(targets)) != len(targets):
        raise ValueError("HTML inputs have conflicting PNG filenames")
    return sorted(files)


def _browser_candidates(options: ReportOptions, bundled: str) -> list[str | None]:
    if options.browser_path is not None:
        if not options.browser_path.is_file():
            raise ValueError(f"browser executable does not exist: {options.browser_path}")
        return [str(options.browser_path)]
    candidates = []
    if Path(bundled).is_file():
        candidates.append(bundled)
    for name in (
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "chrome",
        "msedge",
    ):
        executable = shutil.which(name)
        if executable:
            candidates.append(executable)
    if os.name == "nt":
        for variable in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            directory = os.environ.get(variable)
            if directory:
                for relative in (
                    "Google/Chrome/Application/chrome.exe",
                    "Microsoft/Edge/Application/msedge.exe",
                ):
                    executable = Path(directory) / relative
                    if executable.is_file():
                        candidates.append(str(executable))
    return list(dict.fromkeys(candidates)) or [None]


async def _render_page(page, source: Path, options: ReportOptions) -> bytes:
    await page.goto(source.as_uri(), wait_until="load")
    await page.wait_for_function("""() => Array.from(
        document.querySelectorAll('.plotly-graph-div')
    ).every(graph => graph._fullLayout && graph._fullData)""")
    # Finish asynchronous fonts/Plotly rendering before capturing SVG or WebGL charts.
    graph_count = await page.evaluate("""async () => {
        await document.fonts.ready;
        const graphs = Array.from(document.querySelectorAll('.plotly-graph-div'));
        await Promise.all(graphs.map(graph => Plotly.redraw(graph)));
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        return graphs.length;
    }""")
    if source.parent.name == "figures" and graph_count == 1:
        data_url = await page.evaluate(
            """options => Plotly.toImage(
            document.querySelector('.plotly-graph-div'),
            {format: 'png', width: options.width, height: options.height, scale: options.scale}
        )""",
            {"width": options.png_width, "height": options.png_height, "scale": options.png_scale},
        )
        prefix = "data:image/png;base64,"
        if not data_url.startswith(prefix):
            raise ValueError("Plotly did not return a PNG image")
        return base64.b64decode(data_url[len(prefix) :], validate=True)
    return await page.screenshot(type="png", full_page=True, animations="disabled")


async def _export_async(files: list[Path], options: ReportOptions) -> list[Path]:
    try:
        from playwright.async_api import Error as BrowserError
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError(
            "HTML screenshots require Playwright; install with pip install -e '.[screenshots]'. "
            "Use 'sft-eval render <results-directory>' for browser-free chart PNGs."
        ) from exc
    async with async_playwright() as playwright:
        browser = None
        errors = []
        for executable in _browser_candidates(options, playwright.chromium.executable_path):
            try:
                browser = await playwright.chromium.launch(
                    executable_path=executable,
                    headless=True,
                    args=["--disable-dev-shm-usage", "--allow-file-access-from-files"],
                )
                break
            except BrowserError as exc:
                errors.append(str(exc).splitlines()[0])
        if browser is None:
            raise RuntimeError(
                "HTML screenshots need Chrome/Chromium. "
                "Run 'python -m playwright install chromium' "
                "(Linux containers: 'python -m playwright install --with-deps chromium'), "
                "or set report.browser_path / --browser-path. "
                "Use 'sft-eval render <results-directory>' for browser-free chart PNGs. "
                + "; ".join(errors)
            )
        completed = []
        failures = []
        try:
            context = await browser.new_context(
                viewport={"width": options.png_width, "height": options.png_height},
                device_scale_factor=options.png_scale,
            )
            context.set_default_timeout(options.png_timeout * 1000)
            for index, source in enumerate(files, 1):
                target = source.with_suffix(".png")
                log.info("PNG export %d/%d: %s", index, len(files), target)
                page = await context.new_page()
                try:
                    png = await asyncio.wait_for(
                        _render_page(page, source, options), timeout=options.png_timeout
                    )
                    temporary = target.with_suffix(".png.tmp")
                    temporary.write_bytes(png)
                    temporary.replace(target)
                    completed.append(target)
                except Exception as exc:
                    failures.append(f"{source}: {type(exc).__name__}: {str(exc)[:400]}")
                finally:
                    await page.close()
        finally:
            await browser.close()
    if failures:
        raise RuntimeError(
            f"PNG export failed for {len(failures)} of {len(files)} files; "
            f"{len(completed)} converted successfully. " + "; ".join(failures[:3])
        )
    return completed


def export_html_to_png(inputs: list[Path], options: ReportOptions | None = None) -> list[Path]:
    """Convert every HTML file recursively, keeping each PNG beside its source HTML."""
    files = find_html_files(inputs)
    options = options or ReportOptions()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_export_async(files, options))
    # write_artifacts is synchronous and is also used inside the async evaluation runner.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(_export_async(files, options))).result()
