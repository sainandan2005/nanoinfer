"""Plot the benchmark CSVs as SVG, with no plotting dependency.

matplotlib is deliberately not required: a reviewer should be able to regenerate
the figures from the CSVs with nothing but Python, and SVG is text (so the plots
are diffable, tiny, and render directly in a GitHub README).

The two chart types this file needs are trivial — a line chart and a bar chart —
so hand-writing a few hundred lines of SVG is cheaper than depending on a
100 MB plotting stack for them.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

_WIDTH = 640
_HEIGHT = 380
_MARGIN_LEFT = 66
_MARGIN_RIGHT = 18
_MARGIN_TOP = 44
_MARGIN_BOTTOM = 52
_PALETTE = ("#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#0891b2")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "0") or 0)
    except ValueError:
        return 0.0


def _nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Tick positions rounded to a human-friendly step (1/2/5 x 10^k)."""
    if high <= low:
        high = low + 1.0
    raw_step = (high - low) / max(1, count)
    magnitude = 10 ** math.floor(math.log10(raw_step)) if raw_step > 0 else 1.0
    for multiple in (1, 2, 2.5, 5, 10):
        step = multiple * magnitude
        if step >= raw_step:
            break
    start = math.floor(low / step) * step
    ticks = []
    value = start
    while value <= high + step * 0.5:
        if value >= low - step * 0.001:
            ticks.append(round(value, 10))
        value += step
    return ticks


def _fmt(value: float) -> str:
    if value == int(value):
        return str(int(value))
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _frame(title: str, ylabel: str, y_low: float, y_high: float) -> tuple[list[str], list[float], float]:
    ticks = _nice_ticks(y_low, y_high)
    plot_w = _WIDTH - _MARGIN_LEFT - _MARGIN_RIGHT
    plot_h = _HEIGHT - _MARGIN_TOP - _MARGIN_BOTTOM
    y_lo, y_hi = min(ticks[0], y_low), max(ticks[-1], y_high)

    def y_of(value: float) -> float:
        span = y_hi - y_lo or 1.0
        return _MARGIN_TOP + plot_h * (1.0 - (value - y_lo) / span)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{_HEIGHT}" '
        f'viewBox="0 0 {_WIDTH} {_HEIGHT}" font-family="ui-sans-serif,system-ui,sans-serif">',
        f'<rect width="{_WIDTH}" height="{_HEIGHT}" fill="white"/>',
        f'<text x="{_MARGIN_LEFT}" y="24" font-size="15" font-weight="600" fill="#111827">{title}</text>',
    ]
    for tick in ticks:
        y = y_of(tick)
        parts.append(
            f'<line x1="{_MARGIN_LEFT}" y1="{y:.1f}" x2="{_MARGIN_LEFT + plot_w}" y2="{y:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_MARGIN_LEFT - 8}" y="{y + 4:.1f}" font-size="11" fill="#6b7280" '
            f'text-anchor="end">{_fmt(tick)}</text>'
        )
    parts.append(
        f'<line x1="{_MARGIN_LEFT}" y1="{_MARGIN_TOP}" x2="{_MARGIN_LEFT}" '
        f'y2="{_MARGIN_TOP + plot_h}" stroke="#9ca3af"/>'
    )
    parts.append(
        f'<line x1="{_MARGIN_LEFT}" y1="{_MARGIN_TOP + plot_h}" x2="{_MARGIN_LEFT + plot_w}" '
        f'y2="{_MARGIN_TOP + plot_h}" stroke="#9ca3af"/>'
    )
    parts.append(
        f'<text x="16" y="{_MARGIN_TOP + plot_h / 2}" font-size="11" fill="#374151" '
        f'transform="rotate(-90 16 {_MARGIN_TOP + plot_h / 2})" text-anchor="middle">{ylabel}</text>'
    )
    return parts, ticks, y_of


def line_chart(
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    series: list[tuple[str, list[float], list[float]]],
    *,
    labels: list[str] | None = None,
    notes: list[str] | None = None,
) -> None:
    values = [v for _, _, vs in series for v in vs]
    parts, _, y_of = _frame(title, ylabel, 0.0, max(values) * 1.08)
    plot_w = _WIDTH - _MARGIN_LEFT - _MARGIN_RIGHT
    xs_all = [x for _, xs, _ in series for x in xs]
    x_lo, x_hi = min(xs_all), max(xs_all)
    span = (x_hi - x_lo) or 1.0

    def x_of(value: float) -> float:
        return _MARGIN_LEFT + plot_w * (0.06 + 0.88 * (value - x_lo) / span)

    for index, (x) in enumerate(xs_all if labels else []):
        del index, x
    for index, label in enumerate(labels or []):
        x = x_of(xs_all[index])
        parts.append(
            f'<text x="{x:.1f}" y="{_MARGIN_TOP + _HEIGHT - _MARGIN_BOTTOM + 18}" font-size="11" '
            f'fill="#374151" text-anchor="middle">{label}</text>'
        )
    parts.append(
        f'<text x="{_MARGIN_LEFT + plot_w / 2}" y="{_HEIGHT - 8}" font-size="11" fill="#374151" '
        f'text-anchor="middle">{xlabel}</text>'
    )

    for index, (name, xs, ys) in enumerate(series):
        colour = _PALETTE[index % len(_PALETTE)]
        points = " ".join(f"{x_of(x):.1f},{y_of(y):.1f}" for x, y in zip(xs, ys, strict=False))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for x, y in zip(xs, ys, strict=False):
            parts.append(f'<circle cx="{x_of(x):.1f}" cy="{y_of(y):.1f}" r="3.2" fill="{colour}"/>')
        if len(series) > 1:
            legend_y = _MARGIN_TOP - 14 + index * 0
            parts.append(
                f'<rect x="{_MARGIN_LEFT + 180 + index * 130}" y="{legend_y - 8}" width="10" height="10" '
                f'fill="{colour}"/>'
            )
            parts.append(
                f'<text x="{_MARGIN_LEFT + 196 + index * 130}" y="{legend_y + 1}" font-size="11" '
                f'fill="#374151">{name}</text>'
            )

    for index, note in enumerate(notes or []):
        parts.append(
            f'<text x="{_MARGIN_LEFT}" y="{_MARGIN_TOP + 14 + index * 14}" font-size="11" '
            f'fill="#6b7280">{note}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8", newline="\n")


def bar_chart(
    path: Path,
    title: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    *,
    note: str | None = None,
) -> None:
    parts, _, y_of = _frame(title, ylabel, 0.0, max(values) * 1.15)
    plot_w = _WIDTH - _MARGIN_LEFT - _MARGIN_RIGHT
    slot = plot_w / max(1, len(values))
    bar_w = slot * 0.55
    baseline = y_of(0.0)
    for index, (label, value) in enumerate(zip(labels, values, strict=False)):
        x = _MARGIN_LEFT + slot * (index + 0.5) - bar_w / 2
        top = y_of(value)
        colour = _PALETTE[index % len(_PALETTE)]
        parts.append(
            f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{baseline - top:.1f}" '
            f'fill="{colour}" rx="3"/>'
        )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{top - 6:.1f}" font-size="12" font-weight="600" '
            f'fill="#111827" text-anchor="middle">{_fmt(value)}</text>'
        )
        for offset, line in enumerate(label.split("\n")):
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{baseline + 18 + offset * 14:.1f}" font-size="11" '
                f'fill="#374151" text-anchor="middle">{line}</text>'
            )
    if note:
        parts.append(
            f'<text x="{_MARGIN_LEFT}" y="{_MARGIN_TOP + 14}" font-size="11" fill="#16a34a" '
            f'font-weight="600">{note}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8", newline="\n")


def make_all_plots(results_dir: Path, plots_dir: Path) -> list[Path]:
    """Render every figure the README/docs reference. Returns written paths."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # -- throughput vs concurrency -------------------------------------------
    path = results_dir / "throughput_vs_concurrency.csv"
    if path.exists():
        rows = _read(path)
        concurrency = [_float(r, "concurrency") for r in rows]
        throughput = [_float(r, "throughput_tok_s") for r in rows]
        itl = [_float(r, "itl_mean_ms") for r in rows]
        # Doubling concurrency on a linear axis would bury the 1->2 change and
        # stretch 8->16; plotting by index with explicit doubling labels makes the
        # axis log2-like and honest about the discontinuity the docs discuss.
        positions = [float(index) for index in range(len(rows))]
        labels = [f"{int(c)}" for c in concurrency]
        runs = rows[0].get("repeats") or rows[0].get("runs") or "1"
        spread = ""
        if "throughput_min_tok_s" in rows[-1] and "throughput_max_tok_s" in rows[-1]:
            spread = (
                f"; last point {rows[-1]['throughput_min_tok_s']}-"
                f"{rows[-1]['throughput_max_tok_s']} tok/s across runs"
            )
        out = plots_dir / "throughput_vs_concurrency.svg"
        line_chart(
            out,
            "Aggregate throughput vs concurrency",
            "concurrent sequences (doubling)",
            "output tokens / second",
            [("nanoinfer", positions, throughput)],
            labels=labels,
            notes=[f"median of {runs} runs per point{spread}"],
        )
        written.append(out)
        out2 = plots_dir / "itl_vs_concurrency.svg"
        line_chart(
            out2,
            "Inter-token latency vs concurrency",
            "concurrent sequences (doubling)",
            "mean ITL (ms)",
            [("nanoinfer", positions, itl)],
            labels=labels,
        )
        written.append(out2)

    # -- serial vs batched ---------------------------------------------------
    path = results_dir / "serial_vs_batched.csv"
    if path.exists():
        rows = _read(path)
        wall = [_float(r, "wall_seconds") for r in rows]
        speedup = _float(rows[1], "speedup_median") if len(rows) > 1 else 0.0
        if not speedup and len(wall) > 1 and wall[1]:
            speedup = wall[0] / wall[1]
        note = f"{speedup:.2f}x faster (paired, median)" if speedup else None
        if len(rows) > 1 and rows[1].get("speedup_min"):
            note = f"{speedup:.2f}x faster [{rows[1]['speedup_min']}-{rows[1]['speedup_max']}]"
        out = plots_dir / "serial_vs_batched.svg"
        bar_chart(
            out,
            "Same work, same machine",
            "wall time (s)",
            ["serial\n(one at a time)", "continuous\nbatching"],
            wall,
            note=note,
        )
        written.append(out)

    # -- TTFT vs prompt length ------------------------------------------------
    path = results_dir / "ttft_vs_prompt_length.csv"
    if path.exists():
        rows = _read(path)
        lengths = [_float(r, "prompt_tokens") for r in rows]
        ttft = [_float(r, "ttft_mean_ms") for r in rows]
        positions = [float(index) for index in range(len(rows))]
        out = plots_dir / "ttft_vs_prompt_length.svg"
        line_chart(
            out,
            "Time to first token vs prompt length",
            "prompt tokens (prefill, log-spaced)",
            "TTFT (ms)",
            [("nanoinfer", positions, ttft)],
            labels=[f"{int(v)}" for v in lengths],
            notes=["prefill is O(prompt) work for one output token"],
        )
        written.append(out)

    # -- prefix caching -------------------------------------------------------
    path = results_dir / "prefix_cache.csv"
    if path.exists():
        rows = _read(path)
        ttft = [_float(r, "ttft_mean_ms") for r in rows]
        labels = [row.get("mode", "") for row in rows]
        ratio = _float(rows[1], "ttft_speedup_median") if len(rows) > 1 else 0.0
        if not ratio and len(ttft) > 1 and ttft[1]:
            ratio = ttft[0] / ttft[1]
        note = None
        if ratio:
            note = f"{ratio:.2f}x lower TTFT"
            if len(rows) > 1 and rows[1].get("ttft_speedup_min"):
                note = (
                    f"{ratio:.2f}x lower TTFT "
                    f"[{rows[1]['ttft_speedup_min']}-{rows[1]['ttft_speedup_max']}]"
                )
        out = plots_dir / "prefix_cache.svg"
        bar_chart(
            out,
            "Shared 512-token prompt, 8 requests",
            "mean TTFT (ms)",
            [f"cache\n{label}" for label in labels],
            ttft,
            note=note,
        )
        written.append(out)

    return written


if __name__ == "__main__":  # pragma: no cover
    here = Path(__file__).resolve().parent
    written = make_all_plots(here / "results", here / "plots")
    for item in written:
        print(item)
