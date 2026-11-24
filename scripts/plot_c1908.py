"""Plot measured total and rare coverage at the frozen first-quarter budget checkpoints."""

from pathlib import Path

import numpy as np
import run_ranking_experiment as ranking
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# Rebuild the figure directly from the tracked result without running any models.
ROOT = Path(__file__).resolve().parents[1]


# Draw equally weighted five-pool mean coverage at the reported fixed budgets.
def main():
    # Load aggregate source observations evaluated under the frozen protocol.
    report = ranking.read_json(ROOT / "results/c1908_final_summary.json")
    # Retrieve the primary reference cutoff and budget list from the immutable design.
    cfg = ranking.read_json(ROOT / "configs/c1908_final_v1.json")
    # Show the early evaluation window used by the primary endpoint.
    budgets = [b for b in cfg["metrics"]["budgets"] if b <= 250]
    # Use every independent pool once at each checkpoint.
    primary = str(cfg["reference"]["primary_observations"][1])
    # Select observed methods with distinct and consistently ordered color/marker combinations.
    styles = {"random_30": ("Random (30-order mean)", "#444444", "o", "--"), "diversity": ("Input diversity", "#b65c00", "s", "-"),
              # Distinguish the two total-effectiveness regressors from the rare classifier.
              "ridge": ("Ridge", "#2677ae", "^", "-"), "tree": ("Shallow tree", "#15836e", "D", "-"),
              # Keep the visually distinctive rare classifier consistent across both panels.
              "rare_logistic": ("Rare logistic", "#904b8e", "v", "-")}
    # Allocate two equal panels with a shared pool-budget scale.
    fig = Figure(figsize=(10.8, 4.65), dpi=150, facecolor="white")
    # Render directly to a standalone scientific figure without a desktop window.
    FigureCanvasAgg(fig)
    # Keep the figure title and common method legend separate from the data.
    axes = fig.subplots(1, 2)
    # Measure coverage against the full modeled or reference-defined fault universe.
    for ax, measure, denominator in zip(axes, ("total", "rare"), (report["fault_count"], report["reference"]["rare_counts"][primary]), strict=True):
        # Draw five observed checkpoint series under identical axis limits.
        for method, (label, color, marker, line) in styles.items():
            # Store only the published measurements at the declared budgets.
            values = []
            # Average per-pool counts after evaluating the actual frozen prefixes.
            for b in budgets:
                # Retrieve one pool observation at a time; never pool faults across independent pools.
                observations = [p["thresholds"][primary] for p in report["pools"].values()]
                # Random coverage averages its 30 real permutations within each pool.
                if method == "random_30":
                    # The timed seed-zero run has its own table in the report.
                    counts = [p[method]["budgets"][str(b)][measure]["mean"] for p in observations]
                # The other four series use their own exact method-specific order.
                else:
                    # Directly use the stored number of distinct detected faults.
                    counts = [p["methods"][method]["budgets"][str(b)][measure] for p in observations]
                # Normalize using the complete relevant universe, including pool misses.
                values.append(100 * np.mean(counts) / denominator if denominator else np.nan)
            # Join measured checkpoints with lines and mark each actual observation.
            ax.plot(budgets, values, label=label, color=color, marker=marker, ls=line, lw=1.9, ms=4)
        # Identify the separate outcome and include its scientifically fixed denominator.
        ax.set_title(f"{measure.capitalize()} fault coverage · {denominator:,} faults", loc="left", fontsize=12)
        # Use the same scale for total and rare fractions.
        ax.set(xlim=(-3, 253), ylim=(0, 102), xlabel="Patterns simulated", ylabel="Distinct faults detected (%)")
        # Keep grid lines secondary to the actual observed series.
        ax.grid(axis="y", alpha=0.2)
        # Reduce unnecessary chart borders.
        ax.spines[["right", "top"]].set_visible(False)
    # Explain that the curves summarize only this reserved circuit and its five pools.
    fig.suptitle("c1908 held-out coverage · five-pool means", x=0.075, ha="left", fontsize=16, fontweight="bold")
    # Label all methods once in a common figure legend.
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=9)
    # Reserve room below the x-axis labels for the legend.
    fig.subplots_adjust(left=0.075, right=0.982, bottom=0.23, top=0.82, wspace=0.25)
    # Publish a reproducible static figure from the verified tracked measurements.
    fig.savefig(ROOT / "results/c1908_final_coverage.png")


# Allow the release figure to be regenerated independently of the experiment.
if __name__ == "__main__":
    # Execute only the plotting step.
    main()
