"""Plot and tabulate a results directory written by `kvserve.bench.run`.

python -m kvserve.bench.plot bench/results/apple-m1
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

# Fixed colour per engine (validated categorical slots 1-3), never by rank. vLLM is the
# reference system, so it is a neutral dashed line rather than a fourth hue.
STYLE = {
    "continuous": ("#257de0", "continuous batching + paged KV", "-"),
    "static": ("#f47230", "static batching", "-"),
    "naive": ("#00b894", "naive (one at a time)", "-"),
    "vllm": ("#4d4d4d", "vLLM (reference)", "--"),
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(results_dir: Path) -> dict[str, dict]:
    data = {}
    for engine in STYLE:
        f = results_dir / f"{engine}.json"
        if f.exists():
            data[engine] = json.loads(f.read_text())
    return data


def by_rate(runs: list[dict], key: str) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray]:
    rates = sorted({r["rate"] for r in runs})
    vals = [[r[key] for r in runs if r["rate"] == rate] for rate in rates]
    return (
        rates,
        np.array([np.mean(v) for v in vals]),
        np.array([min(v) for v in vals]),
        np.array([max(v) for v in vals]),
    )


def _label_line_ends(ax, x_end: float, ends: list[tuple[float, str]]) -> None:
    """Name each line at its last point, pushed apart so labels never overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.07
    placed: list[float] = []
    for y, name in sorted(ends):
        y_text = max(y, placed[-1] + gap) if placed else y
        placed.append(y_text)
        ax.annotate(
            name,
            (x_end, y),
            xytext=(x_end + 0.08, y_text),
            textcoords="data",
            va="center",
            color=TEXT,
            fontsize=9,
        )


def rate_label(rate: float) -> str:
    return "all at once" if math.isinf(rate) else f"{rate:g}"


def plot(data: dict[str, dict], out: Path) -> None:
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    panels = [
        ("output_tok_s", 1, "Output throughput (tokens/s)", False),
        ("ttft_p99_s", 1, "p99 time to first token (s)", True),
        ("tpot_p50_s", 1000, "Median time per output token (ms)", False),
        ("e2e_p99_s", 1, "p99 request latency (s)", True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for i, (ax, (key, scale, title, logy)) in enumerate(zip(axes.flat, panels, strict=True)):
        ends = []
        for engine, result in data.items():
            color, _, ls = STYLE[engine]
            rates, mean, lo, hi = by_rate(result["runs"], key)
            x = np.arange(len(rates))
            ax.errorbar(
                x,
                mean * scale,
                yerr=[(mean - lo) * scale, (hi - mean) * scale],
                color=color,
                lw=2,
                ls=ls,
                marker="o",
                ms=8,
                mec="white",
                mew=2,
                capsize=0,
                elinewidth=1.5,
                zorder=3,
            )
            ends.append((mean[-1] * scale, engine))
        if i == 0:  # direct labels on the headline panel only; the legend covers the rest
            _label_line_ends(ax, x[-1], ends)
        ax.set_xticks(x, [rate_label(r) for r in rates])
        ax.set_xlim(-0.3, len(x) - 0.2)
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
        ax.set_xlabel("request rate (req/s)")
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)

    handles = [
        plt.Line2D(
            [], [], color=STYLE[e][0], ls=STYLE[e][2], lw=2, marker="o", ms=8, mec="white", mew=2
        )
        for e in data
    ]
    fig.legend(
        handles,
        [STYLE[e][1] for e in data],
        loc="upper center",
        ncol=len(data),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    any_result = next(iter(data.values()))
    cfg = any_result["config"]
    fig.text(
        0.5,
        0.005,
        f"{any_result['hardware']} · Qwen2.5-0.5B-Instruct fp16 · KV budget {cfg['kv_gb']} GiB "
        f"for every engine · {cfg['num_requests']} requests/run, {cfg['repeats']} repeats "
        "(dot = mean, bar = min–max)",
        ha="center",
        color=MUTED,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out, dpi=150, facecolor="white")


def table(data: dict[str, dict]) -> str:
    rows = [
        "| engine | rate (req/s) | output tok/s | p99 TTFT (s) | p50 TPOT (ms) | "
        "p99 latency (s) | peak running seqs |",
        "|---|---|---|---|---|---|---|",
    ]
    for engine, result in data.items():
        runs = result["runs"]
        for rate in sorted({r["rate"] for r in runs}):
            rs = [r for r in runs if r["rate"] == rate]

            def m(k, rs=rs):
                return np.mean([r[k] for r in rs])

            rows.append(
                f"| {engine} | {rate_label(rate)} | {m('output_tok_s'):.0f} | "
                f"{m('ttft_p99_s'):.2f} | {m('tpot_p50_s') * 1000:.0f} | "
                f"{m('e2e_p99_s'):.1f} | {max(r['peak_running'] for r in rs):.0f} |"
            )
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="kvserve.bench.plot")
    p.add_argument("results_dir", type=Path)
    args = p.parse_args(argv)
    data = load(args.results_dir)
    if not data:
        raise SystemExit(f"no results in {args.results_dir}")
    plot(data, args.results_dir / "summary.png")
    (args.results_dir / "summary.md").write_text(table(data))
    print((args.results_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
