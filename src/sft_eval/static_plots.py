"""Draw the framework's Plotly chart data directly to PNG using browser-free Agg."""

from __future__ import annotations

import base64
import html
import re
from numbers import Real
from pathlib import Path

import numpy as np

from .config import ReportOptions

COLORS = ("#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3")
MARKERS = {
    "circle": "o",
    "square": "s",
    "diamond": "D",
    "cross": "P",
    "x": "x",
    "triangle-up": "^",
    "triangle-down": "v",
    "star": "*",
}


def _array(value) -> np.ndarray:
    if value is None:
        return np.array([])
    if isinstance(value, dict) and "bdata" in value:
        return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
    return np.asarray(value)


def _text(value) -> str:
    return html.unescape(re.sub(r"<[^>]*>", "", str(value or "")))


def _color(trace, index: int):
    color = trace.marker.color
    if not isinstance(color, str):
        return COLORS[index % len(COLORS)]
    if color.startswith(("rgb(", "rgba(")):
        values = [float(item) for item in re.findall(r"[\d.]+", color)]
        return tuple(item / 255 for item in values[:3]) + tuple(values[3:])
    return color


def _categories(traces):
    values = []
    for trace in traces:
        values.extend(_array(trace.x).tolist())
    return list(dict.fromkeys(values))


def _draw_bars(axis, traces, layout):
    categories = _categories(traces)
    numeric = bool(categories) and all(isinstance(value, Real) for value in categories)
    positions = np.asarray(categories, dtype=float) if numeric else np.arange(len(categories))
    locations = dict(zip(categories, positions))
    spacing = np.diff(np.sort(np.unique(positions)))
    base_width = float(spacing.min()) * 0.8 if len(spacing) else 0.8
    mode = layout.barmode or "group"
    positive = dict.fromkeys(categories, 0.0)
    negative = dict.fromkeys(categories, 0.0)
    for index, trace in enumerate(traces):
        x, y = _array(trace.x), _array(trace.y).astype(float)
        centers = np.array([locations[value] for value in x], dtype=float)
        width = _array(trace.width) if trace.width is not None else base_width
        bottom = None
        if mode == "group":
            width = base_width / max(1, len(traces))
            centers += (index - (len(traces) - 1) / 2) * width
        elif mode in {"stack", "relative"}:
            bottom = []
            for value, height in zip(x, y):
                totals = positive if height >= 0 else negative
                bottom.append(totals[value])
                totals[value] += height
        axis.bar(
            centers,
            y,
            width=width,
            bottom=bottom,
            color=_color(trace, index),
            alpha=trace.opacity if trace.opacity is not None else 1,
            label=trace.name or None,
        )
    if not numeric or len(categories) <= 20:
        axis.set_xticks(positions, [_text(value) for value in categories])
    if not numeric and any(len(str(value)) > 20 for value in categories):
        axis.tick_params(axis="x", labelrotation=20)


def _draw_boxes(axis, traces):
    categories = _categories(traces)
    if not categories:
        categories = [trace.name or str(index) for index, trace in enumerate(traces)]
    active = {
        value: [
            index
            for index, trace in enumerate(traces)
            if value in _array(trace.x) or (trace.x is None and value == (trace.name or str(index)))
        ]
        for value in categories
    }
    for index, trace in enumerate(traces):
        y = _array(trace.y).astype(float)
        x = _array(trace.x) if trace.x is not None else np.repeat(trace.name or str(index), len(y))
        labelled = False
        for position, value in enumerate(categories):
            selected = y[x == value]
            selected = selected[np.isfinite(selected)]
            if not len(selected):
                continue
            members = active[value]
            width = 0.65 / max(1, len(members))
            center = position + (members.index(index) - (len(members) - 1) / 2) * width
            artists = axis.boxplot(
                [selected],
                positions=[center],
                widths=width,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops={"facecolor": _color(trace, index), "alpha": 0.75},
                medianprops={"color": "#26364a"},
            )
            if not labelled and trace.name:
                artists["boxes"][0].set_label(trace.name)
                labelled = True
    axis.set_xticks(range(len(categories)), [_text(value) for value in categories])


def _draw_scatter(axis, traces):
    for index, trace in enumerate(traces):
        x, y = _array(trace.x).astype(float), _array(trace.y).astype(float)
        finite = np.isfinite(x) & np.isfinite(y)
        mode = trace.mode or "lines"
        color = _color(trace, index)
        symbol = trace.marker.symbol if isinstance(trace.marker.symbol, str) else "circle"
        if "lines" in mode:
            axis.plot(
                x[finite],
                y[finite],
                color=color,
                label=trace.name or None,
                marker=MARKERS.get(symbol, "o") if "markers" in mode else None,
            )
        else:
            size = trace.marker.size if isinstance(trace.marker.size, Real) else 6
            opacity = trace.opacity if trace.opacity is not None else trace.marker.opacity
            axis.scatter(
                x[finite],
                y[finite],
                s=size**2,
                color=color,
                marker=MARKERS.get(symbol, "o"),
                alpha=opacity if isinstance(opacity, Real) else 0.7,
                label=trace.name or None,
            )


def write_figure_png(figure, target: Path, options: ReportOptions):
    """Render bars/histograms, boxes, and UMAP scatter plots without HTML or Chromium."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    canvas_figure = Figure(
        figsize=(options.png_width / 100, options.png_height / 100),
        dpi=100 * options.png_scale,
        layout="constrained",
        facecolor="white",
    )
    canvas = FigureCanvasAgg(canvas_figure)
    axis = canvas_figure.subplots()
    try:
        traces = [trace for trace in figure.data if trace.visible not in (False, "legendonly")]
        types = {trace.type for trace in traces}
        if types <= {"bar"}:
            _draw_bars(axis, traces, figure.layout)
        elif types <= {"box"}:
            _draw_boxes(axis, traces)
        elif types <= {"scatter", "scattergl"}:
            _draw_scatter(axis, traces)
        else:
            raise ValueError(f"unsupported static chart types: {sorted(types)}")
        axis.set_title(_text(figure.layout.title.text), loc="left", pad=16)
        axis.set_xlabel(_text(figure.layout.xaxis.title.text))
        axis.set_ylabel(_text(figure.layout.yaxis.title.text))
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for name, setter in (("xaxis", axis.set_xlim), ("yaxis", axis.set_ylim)):
            limits = getattr(figure.layout, name).range
            if limits and all(isinstance(value, Real) for value in limits):
                setter(limits)
        handles, labels = axis.get_legend_handles_labels()
        if handles and figure.layout.showlegend is not False:
            axis.legend(
                handles,
                [_text(label) for label in labels],
                loc="upper left",
                bbox_to_anchor=(1.01, 1),
                frameon=False,
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".png.tmp")
        canvas.print_png(temporary)
        temporary.replace(target)
    finally:
        canvas_figure.clear()
