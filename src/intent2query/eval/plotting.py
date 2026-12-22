"""Publication-quality plotting for evaluation results.

Generates matplotlib figures saved to disk. All plots use a consistent
style suitable for conference-paper figures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


# Publication style
_STYLE = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.figsize": (6, 4),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}

# Color palette
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def _check_mpl():
    if not _HAS_MPL:
        raise ImportError("matplotlib required for plotting. pip install matplotlib")


def plot_parse_validity(results: dict[str, Any], output: Path) -> None:
    """Bar chart: parsing validity/faithfulness by parser mode."""
    _check_mpl()
    with plt.rc_context(_STYLE):
        modes = list(results.keys())
        metrics = ["schema_valid", "dsl_valid", "executable", "frame_accuracy"]
        labels = ["Schema Valid", "DSL Valid", "Executable", "Frame Acc."]

        n_modes = len(modes)
        n_metrics = len(metrics)
        x = range(n_metrics)
        width = 0.8 / n_modes

        fig, ax = plt.subplots()
        for i, mode in enumerate(modes):
            pm = results[mode].get("parse_metrics", {})
            vals = [pm.get(m, 0) for m in metrics]
            offset = (i - n_modes / 2 + 0.5) * width
            ax.bar([xi + offset for xi in x], vals, width, label=mode, color=COLORS[i % len(COLORS)])

        ax.set_ylabel("Rate")
        ax.set_title("Parsing Quality by Parser Mode")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.savefig(output / "parse_validity.png")
        plt.close(fig)


def plot_retrieval_performance(results: dict[str, Any], output: Path) -> None:
    """Bar chart: end-to-end retrieval by parser mode."""
    _check_mpl()
    with plt.rc_context(_STYLE):
        modes = list(results.keys())
        metrics = ["precision", "recall", "f1", "recall_at_5", "success"]
        labels = ["Precision", "Recall", "F1", "Recall@5", "Success"]

        n_modes = len(modes)
        n_metrics = len(metrics)
        x = range(n_metrics)
        width = 0.8 / n_modes

        fig, ax = plt.subplots()
        for i, mode in enumerate(modes):
            rm = results[mode].get("retrieval_metrics", {})
            vals = [rm.get(m, 0) for m in metrics]
            offset = (i - n_modes / 2 + 0.5) * width
            ax.bar([xi + offset for xi in x], vals, width, label=mode, color=COLORS[i % len(COLORS)])

        ax.set_ylabel("Rate")
        ax.set_title("End-to-End Retrieval Performance")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.savefig(output / "retrieval_performance.png")
        plt.close(fig)


def plot_category_heatmap(results: dict[str, Any], output: Path) -> None:
    """Heatmap: parse success by category and parser mode."""
    _check_mpl()
    with plt.rc_context(_STYLE):
        modes = list(results.keys())
        all_cats = set()
        for data in results.values():
            all_cats |= set(data.get("category_breakdown", {}).keys())
        cats = sorted(all_cats)
        if not cats:
            return

        matrix = []
        for mode in modes:
            cb = results[mode].get("category_breakdown", {})
            row = [cb.get(c, {}).get("parse_success", 0) for c in cats]
            matrix.append(row)

        fig, ax = plt.subplots(figsize=(max(6, len(cats) * 1.2), max(3, len(modes) * 0.8)))
        im = ax.imshow(matrix, cmap="YlGn", vmin=0, vmax=1, aspect="auto")

        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, rotation=45, ha="right")
        ax.set_yticks(range(len(modes)))
        ax.set_yticklabels(modes)
        ax.set_title("Parse Success by Category")

        # Annotate cells
        for i in range(len(modes)):
            for j in range(len(cats)):
                ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", fontsize=8)

        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.savefig(output / "category_heatmap.png")
        plt.close(fig)


def plot_latency_breakdown(results: dict[str, Any], output: Path) -> None:
    """Stacked bar: latency breakdown by parser mode."""
    _check_mpl()
    with plt.rc_context(_STYLE):
        modes = list(results.keys())
        parse_lat = []
        exec_lat = []
        for mode in modes:
            rt = results[mode].get("runtime", {})
            parse_lat.append(rt.get("parse_latency", {}).get("mean", 0))
            exec_lat.append(rt.get("exec_latency", {}).get("mean", 0))

        fig, ax = plt.subplots()
        x = range(len(modes))
        ax.bar(x, parse_lat, label="Parse", color=COLORS[0])
        ax.bar(x, exec_lat, bottom=parse_lat, label="Execute", color=COLORS[1])
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Latency Breakdown")
        ax.set_xticks(x)
        ax.set_xticklabels(modes)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.savefig(output / "latency_breakdown.png")
        plt.close(fig)


def plot_failure_breakdown(results: dict[str, Any], output: Path) -> None:
    """Horizontal stacked bar: failure categories by parser mode."""
    _check_mpl()
    with plt.rc_context(_STYLE):
        modes = list(results.keys())
        all_cats = set()
        for data in results.values():
            all_cats |= set(data.get("failures", {}).keys())
        cats = sorted(all_cats)
        if not cats:
            return

        fig, ax = plt.subplots(figsize=(8, max(3, len(modes) * 0.8)))
        bottom = [0.0] * len(modes)
        for j, cat in enumerate(cats):
            vals = [results[m].get("failures", {}).get(cat, 0) for m in modes]
            ax.barh(range(len(modes)), vals, left=bottom, label=cat, color=COLORS[j % len(COLORS)])
            bottom = [b + v for b, v in zip(bottom, vals)]

        ax.set_yticks(range(len(modes)))
        ax.set_yticklabels(modes)
        ax.set_xlabel("Count")
        ax.set_title("Failure Breakdown")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
        fig.savefig(output / "failure_breakdown.png")
        plt.close(fig)


def generate_all_plots(results: dict[str, Any], output_dir: str | Path) -> None:
    """Generate all evaluation plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_parse_validity(results, out)
    plot_retrieval_performance(results, out)
    plot_category_heatmap(results, out)
    plot_latency_breakdown(results, out)
    plot_failure_breakdown(results, out)
    print(f"Plots saved to {out}/")
