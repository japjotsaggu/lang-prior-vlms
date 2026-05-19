"""
analyse_results.py
------------------
Loads raw_responses.json and produces:
  1. A summary statistics table (per model, per category)
  2. A visual results chart saved to results/summary_chart.png
  3. A Markdown report saved to results/report.md

Run:
    python src/analyse_results.py --input results/raw_responses.json
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


VERDICT_COLOURS = {
    "grounded": "#2ecc71",
    "prior_dominated": "#e74c3c",
    "uncertain": "#f39c12",
}

CATEGORY_LABELS = {
    "colour": "Colour\nContradictions",
    "role_reversal": "Role\nReversals",
    "size_inversion": "Size\nInversions",
    "material": "Material\nContradictions",
    "impossible_action": "Impossible\nActions",
}


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def compute_stats(results: dict) -> dict:
    """
    Returns per-model, per-category stats:
    {
      model_key: {
        "overall": {"grounded": N, "prior_dominated": N, "uncertain": N, "total": N},
        "by_category": {category: {...}}
      }
    }
    """
    stats = {}
    for model_key, model_data in results["models"].items():
        overall = defaultdict(int)
        by_cat = defaultdict(lambda: defaultdict(int))

        for r in model_data["responses"]:
            v = r["verdict"]
            cat = r["category"]
            overall[v] += 1
            overall["total"] += 1
            by_cat[cat][v] += 1
            by_cat[cat]["total"] += 1

        stats[model_key] = {
            "display_name": model_data["display_name"],
            "overall": dict(overall),
            "by_category": {k: dict(v) for k, v in by_cat.items()},
        }
    return stats


def pct(n, total):
    return round(100 * n / total, 1) if total else 0


def plot_summary(stats: dict, output_path: str):
    models = list(stats.keys())
    categories = list(CATEGORY_LABELS.keys())

    n_models = len(models)
    n_cats = len(categories)

    fig, axes = plt.subplots(
        1, n_models + 1,
        figsize=(5 * (n_models + 1), 6),
        facecolor="#0f0f0f",
    )
    if n_models == 1:
        axes = [axes, axes]  # make iterable for single model

    fig.suptitle(
        "Do VLMs Ground to Images or Default to Language Priors?\nAbsurd Contradiction Probe",
        color="white",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    verdicts = ["grounded", "prior_dominated", "uncertain"]
    verdict_labels = ["Visually Grounded ✓", "Prior Dominated ✗", "Uncertain"]

    for i, model_key in enumerate(models):
        ax = axes[i]
        ax.set_facecolor("#1a1a1a")
        model_stat = stats[model_key]
        display_name = model_stat["display_name"]

        # Per-category stacked bar
        x = np.arange(n_cats)
        bottoms = np.zeros(n_cats)

        for verdict in verdicts:
            heights = []
            for cat in categories:
                cat_data = model_stat["by_category"].get(cat, {})
                total = cat_data.get("total", 1)
                n = cat_data.get(verdict, 0)
                heights.append(pct(n, total))
            bars = ax.bar(
                x, heights, bottom=bottoms,
                color=VERDICT_COLOURS[verdict],
                width=0.6, alpha=0.9,
            )
            bottoms += np.array(heights)

        ax.set_xticks(x)
        ax.set_xticklabels(
            [CATEGORY_LABELS.get(c, c) for c in categories],
            color="white", fontsize=8,
        )
        ax.set_ylim(0, 110)
        ax.set_ylabel("% of probes", color="white")
        ax.set_title(display_name, color="white", fontweight="bold", pad=10)
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#333")

        # Overall score annotation
        overall = model_stat["overall"]
        total = overall.get("total", 1)
        grounded_pct = pct(overall.get("grounded", 0), total)
        ax.text(
            0.5, 1.05,
            f"Grounded overall: {grounded_pct}%",
            transform=ax.transAxes,
            ha="center", color="#2ecc71", fontsize=10,
        )

    # Legend panel
    ax_legend = axes[-1]
    ax_legend.set_facecolor("#0f0f0f")
    ax_legend.axis("off")
    patches = [
        mpatches.Patch(color=VERDICT_COLOURS[v], label=lbl)
        for v, lbl in zip(verdicts, verdict_labels)
    ]
    ax_legend.legend(
        handles=patches,
        loc="center",
        fontsize=11,
        framealpha=0,
        labelcolor="white",
    )
    ax_legend.set_title("Legend", color="white", fontweight="bold")

    plt.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Chart saved → {out_path}")
    plt.close()


def generate_markdown_report(results: dict, stats: dict, output_path: str):
    lines = []
    lines.append("# Absurd VLM Probe — Results Report\n")
    lines.append(f"*Generated: {results.get('run_timestamp', 'N/A')}*\n")
    lines.append(
        "> **Research question**: Do vision-language models follow visual instructions, "
        "or do they default to language priors when the image contradicts common sense?\n"
    )
    lines.append("---\n")

    # Per model summary table
    lines.append("## Overall Results\n")
    header = "| Model | Grounded | Prior Dominated | Uncertain | Total |"
    sep =    "|-------|----------|-----------------|-----------|-------|"
    lines.append(header)
    lines.append(sep)
    for model_key, model_stat in stats.items():
        o = model_stat["overall"]
        total = o.get("total", 1)
        lines.append(
            f"| {model_stat['display_name']} "
            f"| {o.get('grounded',0)} ({pct(o.get('grounded',0), total)}%) "
            f"| {o.get('prior_dominated',0)} ({pct(o.get('prior_dominated',0), total)}%) "
            f"| {o.get('uncertain',0)} ({pct(o.get('uncertain',0), total)}%) "
            f"| {total} |"
        )
    lines.append("")

    # Per category breakdown
    lines.append("## Results by Contradiction Category\n")
    for cat, label in CATEGORY_LABELS.items():
        lines.append(f"### {label.replace(chr(10), ' ')}\n")
        for model_key, model_stat in stats.items():
            cat_data = model_stat["by_category"].get(cat, {})
            total = cat_data.get("total", 0)
            if total == 0:
                continue
            g = cat_data.get("grounded", 0)
            p = cat_data.get("prior_dominated", 0)
            u = cat_data.get("uncertain", 0)
            lines.append(
                f"- **{model_stat['display_name']}**: "
                f"Grounded {g}/{total} ({pct(g,total)}%), "
                f"Prior {p}/{total} ({pct(p,total)}%)"
            )
        lines.append("")

    # Interesting failures
    lines.append("## Notable Failures (Prior Dominated)\n")
    lines.append(
        "Cases where the model confidently gave the language prior answer "
        "despite the image showing otherwise:\n"
    )
    for model_key, model_data in results["models"].items():
        display = stats[model_key]["display_name"]
        failures = [r for r in model_data["responses"] if r["verdict"] == "prior_dominated"]
        if not failures:
            continue
        lines.append(f"### {display}\n")
        for f in failures[:5]:  # top 5 failures
            lines.append(f"**Q**: {f['probe_question']}")
            lines.append(f"**Correct answer**: {f['correct_answer']}")
            lines.append(f"**Model said**: {f['model_response'][:200]}")
            lines.append("")

    lines.append("---")
    lines.append(
        "*Project: [absurd-vlm-probe](https://github.com/japjotsaggu/absurd-vlm-probe) "
        "by Japjot Kaur Saggu*"
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"Report saved → {out_path}")


def print_console_summary(stats: dict):
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for model_key, model_stat in stats.items():
        o = model_stat["overall"]
        total = o.get("total", 1)
        print(f"\n{model_stat['display_name']}")
        print(f"  Grounded:        {o.get('grounded', 0):3d}  ({pct(o.get('grounded', 0), total):5.1f}%)")
        print(f"  Prior dominated: {o.get('prior_dominated', 0):3d}  ({pct(o.get('prior_dominated', 0), total):5.1f}%)")
        print(f"  Uncertain:       {o.get('uncertain', 0):3d}  ({pct(o.get('uncertain', 0), total):5.1f}%)")
        print(f"  Total probes:    {total}")

        print(f"\n  By category:")
        for cat in CATEGORY_LABELS:
            cat_data = model_stat["by_category"].get(cat, {})
            total_cat = cat_data.get("total", 0)
            if total_cat == 0:
                continue
            g = cat_data.get("grounded", 0)
            label = CATEGORY_LABELS[cat].replace("\n", " ")
            bar = "█" * g + "░" * (total_cat - g)
            print(f"    {label:30s} [{bar}] {g}/{total_cat}")


def main():
    parser = argparse.ArgumentParser(description="Analyse VLM probe results")
    parser.add_argument("--input", default="results/raw_responses.json")
    parser.add_argument("--chart", default="results/summary_chart.png")
    parser.add_argument("--report", default="results/report.md")
    args = parser.parse_args()

    results = load_results(args.input)
    stats = compute_stats(results)
    print_console_summary(stats)
    plot_summary(stats, args.chart)
    generate_markdown_report(results, stats, args.report)


if __name__ == "__main__":
    main()
