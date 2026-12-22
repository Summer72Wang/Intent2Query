"""Redraw the paper's result figures from benchmark/ and results/.

    python experiments/make_figures.py [out_dir]      (default: results/figures)

  retrieval_comparison.pdf   Figure 1: LADDMS P/R/F1 by difficulty for Intent2Query and seven baselines
  medhard_<corpus>.pdf       Figures 2-4: medium and hard intents pooled, P/R/F1 of every method on one dataset
  ablation_lines.pdf         Figure 5: the ablation configurations of Table 12 by difficulty

A method run on part of a corpus (in the shipped results: the LLM judges on the LADDMS 100-intent subset) is shown
over the intents it covers and is not highlighted as the best baseline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tables as T  # noqa: E402  (loads the per-intent results)

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else T.RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def mean_prf(m, c, qs):
    d = T.PRF[(m, c)]
    a = np.array([[d[q]["p"], d[q]["r"], d[q]["f1"]] for q in qs if q in d])
    return a.mean(0)


# ---------------------------------------------------------------- Figure 1
def figure1():
    methods = [("judge_qwen7b", "LLM-as-Judge (7B)", "#F5A623"), ("judge_qwen14b", "LLM-as-Judge (14B)", "#C8641B"),
               ("nl2ltl", "NL2LTL-Rule", "#9E9E9E"), ("fewshot_k3", r"Few-Shot ($k$=3)", "#85B6E8"),
               ("minilm_v1cap", "Embedding Retrieval", "#9B59B6"), ("refav", "RefAV", "#A93226"),
               ("qbe_dt", r"QBE-DT ($k$=10)", "#2E6DB4"), ("i2q", "Intent2Query", "#2ECC71")]
    panels = [("Easy Query", "easy"), ("Medium Query", "medium"), ("Hard Query", "hard"), ("Overall", None)]
    fig, axes = plt.subplots(1, 4, figsize=(1115.2 / 72, 347.72 / 72), sharey=True)
    fig.subplots_adjust(left=0.074, right=0.982, top=0.835, bottom=0.352, wspace=0.13)
    n, x = len(methods), np.arange(3)
    width = 0.8 / n
    labels = []
    for ax, (title, dn) in zip(axes, panels):
        qs = [q for q in T.IDS["laddms"] if dn is None or T.DIFF["laddms"][q] == dn]
        for j, (m, lab, col) in enumerate(methods):
            vals = mean_prf(m, "laddms", qs)
            xs = x - 0.4 + width * (j + 0.5)
            main = m == "i2q"
            ax.bar(xs, vals, width, color=col, label=lab, zorder=3, edgecolor="black" if main else "none",
                   linewidth=2.0 if main else 0)
            if main:
                for xi, v in zip(xs, vals):
                    t = ax.text(xi, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=17, fontweight="bold",
                                color="#1E8449", zorder=5,
                                bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.9))
                    labels.append((ax, t, xi, v))
        ax.set_title(f"{title}\n($N$={len(qs)})", fontsize=22, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["P", "R", "F1"], fontsize=23)
        ax.set_ylim(0, 1.15)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.tick_params(axis="y", labelsize=22, length=6, width=1.2)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.grid(axis="y", color="#D9D9D9", linewidth=1.3, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Metric Value", fontsize=24)
    h, lab = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, lab, loc="lower center", ncol=4, fontsize=17, frameon=True, bbox_to_anchor=(0.528, 0.012),
                     columnspacing=1.3, handlelength=2.0, borderpad=0.45, labelspacing=0.35)
    leg.get_texts()[-1].set_fontweight("bold")
    fig.canvas.draw()   # lift a value label that would cover a taller neighbouring bar
    rend = fig.canvas.get_renderer()
    for ax, t, xi, v in labels:
        bb = t.get_window_extent(renderer=rend).transformed(ax.transData.inverted())
        tops = [p.get_height() for p in ax.patches
                if p.get_x() < bb.x1 and p.get_x() + p.get_width() > bb.x0 and abs(p.get_x() + p.get_width() / 2 - xi) > 1e-9]
        need = max([0.0] + [hh for hh in tops if hh > bb.y0 - 0.01])
        if need:
            t.set_y(need + 0.025)
            ax.plot([xi, xi], [v + 0.005, need + 0.022], color="#1E8449", linewidth=1.2, zorder=4)
    fig.savefig(OUT / "retrieval_comparison.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figures 2-4
def figure_medhard(c):
    methods = [("fewshot_k1", r"Few-Shot ($k$=1)", "#AED6F1"), ("fewshot_k3", r"Few-Shot ($k$=3)", "#5DADE2"),
               ("fewshot_k10", r"Few-Shot ($k$=10)", "#2E6DB4"), ("judge_qwen7b", "LLM-as-Judge (7B)", "#F5A623"),
               ("judge_qwen14b", "LLM-as-Judge (14B)", "#C8641B"), ("minilm_v1cap", "Embedding Retrieval", "#9B59B6"),
               ("ms_marco", "Embed + Rerank", "#C39BD3"), ("qbe_dt", r"QBE-DT ($k$=10)", "#CD6155"),
               ("qbe_svm", r"QBE-SVM ($k$=10)", "#D98880"), ("qbe_stl", r"QBE-STL ($k$=10)", "#E6B0AA"),
               ("nl2ltl", "NL2LTL-Rule", "#9E9E9E"), ("refav", "RefAV", "#A93226"), ("i2q", "Intent2Query", "#2ECC71")]
    qs = [q for q in T.IDS[c] if T.DIFF[c][q] != "easy"]
    fig, axes = plt.subplots(1, 3, figsize=(1050.06 / 72, 419.76 / 72), sharey=True)
    fig.subplots_adjust(left=0.185, right=0.962, top=0.925, bottom=0.075, wspace=0.19)
    ys = np.arange(len(methods))[::-1]
    for j, (ax, name) in enumerate(zip(axes, ("Precision", "Recall", "F1"))):
        vals = [mean_prf(m, c, qs)[j] for m, _, _ in methods]
        cand = [i for i, (m, _, _) in enumerate(methods) if m != "i2q" and not T.partial(m, c)]
        best, i2q = max(cand, key=lambda i: vals[i]), len(methods) - 1
        hi = best if vals[best] > vals[i2q] else None
        for i, ((m, _, col), v, y) in enumerate(zip(methods, vals, ys)):
            main = m == "i2q"
            ax.barh(y, v, height=0.8, color=col, edgecolor="#222222" if main else "none", linewidth=2.0 if main else 0,
                    zorder=3)
            style = (dict(color="#1E8449", fontweight="bold") if main else
                     dict(color="#B9541A", fontweight="bold") if i == hi else dict(color="#444444"))
            ax.text(v + 0.012, y, f"{v:.3f}", va="center", ha="left", fontsize=13.5, zorder=4, **style)
        ax.set_title(name, fontsize=17, pad=8)
        ax.set_xlim(0, 1.16)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=14.5)
        ax.grid(axis="x", color="#D9D9D9", linewidth=1.2, zorder=0)
        ax.set_ylim(-0.6, len(methods) - 0.4)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab for _, lab, _ in methods], fontsize=15.5)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.savefig(OUT / f"medhard_{c}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 5
def boolean_ndcg_per_intent():
    disc = 1.0 / np.log2(np.arange(2, 12))

    def ndcg10(order, rel):
        r = rel[order[:10]]
        ideal = disc[:min(10, int(rel.sum()))].sum()
        return float((r * disc[:len(r)]).sum() / ideal) if ideal > 0 else np.nan
    rng = np.random.default_rng(42)
    out = {}
    for q in T.IDS["laddms"]:
        r = T.I2Q["laddms"][q]
        rel = r["posmask"].astype(float)
        if rel.sum() == 0:
            continue
        m, u = np.where(r["score"] > 0)[0], np.where(r["score"] <= 0)[0]
        out[q] = float(np.mean([ndcg10(np.concatenate([rng.permutation(m), rng.permutation(u)]), rel) for _ in range(30)]))
    return out


def figure_ablation():
    conf = [("Full (I2Q)", "rule", "#2ECC71", "-", "o"), ("No types", "no_types", "#2E86DE", "--", "v"),
            ("No map", "no_map", "#E74C3C", "--", "s"), ("No pairwise", "no_pairwise", "#8E44AD", "--", "D"),
            ("No temporal", "no_temporal", "#F39C12", "--", "^"), ("No macros", "no_macros", "#16A085", ":", "P"),
            ("Boolean-only", "BOOL", "#34495E", "-.", "x"), ("No ranking", "BOOL", "#C0392B", ":", "1")]
    boolean = boolean_ndcg_per_intent()
    groups = ["easy", "medium", "hard", None]
    series = {}
    for name, cfg, *_ in conf:
        r = T.I2Q["laddms"] if cfg in ("rule", "BOOL") else T.i2q_results(cfg, "laddms")
        vals = {}
        for k in ("p", "r", "f1", "ndcg10"):
            per = {q: (boolean[q] if (cfg == "BOOL" and k == "ndcg10") else
                       (r[q]["rank10"][2] if k == "ndcg10" else r[q][k])) for q in T.IDS["laddms"]}
            vals[k] = [float(np.mean([per[q] for q in T.IDS["laddms"] if g is None or T.DIFF["laddms"][q] == g]))
                       for g in groups]
        series[name] = vals
    fig, axes = plt.subplots(1, 4, figsize=(1115.74 / 72, 363.53 / 72), sharey=True)
    fig.subplots_adjust(left=0.062, right=0.995, top=0.91, bottom=0.30, wspace=0.17)
    for ax, (k, title) in zip(axes, [("p", "Precision"), ("r", "Recall"), ("f1", "F1"), ("ndcg10", "nDCG@10")]):
        for name, _, col, ls, mk in conf:
            main = name.startswith("Full")
            ax.plot(range(4), series[name][k], color=col, linestyle=ls, marker=mk, linewidth=4.0 if main else 2.2,
                    markersize=11 if main else 7, markeredgecolor="white" if main else col, zorder=5 if main else 3,
                    label=name)
        ax.set_title(title, fontsize=19, pad=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Easy", "Medium", "Hard", "Overall"], fontsize=16)
        ax.set_xlim(-0.35, 3.35)
        ax.set_ylim(0, 1.02)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.tick_params(axis="y", labelsize=17)
        ax.grid(color="#D9D9D9", linewidth=1.1, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Metric Value", fontsize=20)
    h, lab = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, lab, loc="lower center", ncol=4, fontsize=17, frameon=True, bbox_to_anchor=(0.5, 0.0),
                     columnspacing=2.0, handlelength=3.0)
    leg.get_texts()[0].set_fontweight("bold")
    fig.savefig(OUT / "ablation_lines.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figure1()
    for c in T.CORP:
        figure_medhard(c)
    figure_ablation()
    print("figures written to", OUT)
