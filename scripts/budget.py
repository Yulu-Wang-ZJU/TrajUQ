"""Summarize frozen M/T budgets, paired bootstrap intervals and observation costs."""
import argparse
from pathlib import Path

from trajuq.budget import summarize_budgets
from trajuq.reporting import load_readouts


def plot_budgets(reports, out):
    """Draw the budget and sensitivity panels from the supplied estimates."""
    from matplotlib.figure import Figure

    grid, cross = reports["matched"], reports["cross_budget"]
    meta = reports["summary"].iloc[0]
    style = {"M": ("#315980", "o"), "T": ("#b94f2e", "s")}
    scope = f"{meta.pooled_questions} questions · {meta.nodes} model–task pairs · {meta.outer_folds} folds"
    if meta.is_smoke:
        scope = "Synthetic observations · " + scope

    def panels():
        fig = Figure(figsize=(10.8, 4.4), layout="constrained")
        axes = fig.subplots(1, 2)
        fig.suptitle(scope, fontsize=10, color="#475569")
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce3e9", linewidth=.6)
        return fig, axes

    fig, (left, right) = panels()
    for arm, (color, marker) in style.items():
        for depth, rows in grid.groupby("H", sort=True):
            rows = rows.sort_values("K")
            strong = depth == 64
            left.plot(rows.tokens, rows["brier_" + arm], marker=marker, color=color,
                      lw=2 if strong else 1, alpha=1 if strong else .32, ms=5 if strong else 3,
                      label=f"{arm} at H = 64" if strong else None)
    left.axhline(cross.brier_M_reference.iloc[0], ls="--", color="#51555a", lw=1,
                 label="M(10, 64)")
    left.set(title="Frozen readouts across 24 budgets", xlabel="Mean observation tokens per prefix",
             ylabel="Brier score")
    left.legend(frameon=False, fontsize=8)
    focus = cross.loc[(cross.H == 64) & (cross.K < 10)].sort_values("K")
    right.axvline(0, ls="--", color="#51555a", lw=1)
    right.hlines(range(len(focus)), 1000*focus.simultaneous_low, 1000*focus.simultaneous_high,
                 lw=2, color=style["T"][0])
    right.scatter(1000*focus.T_minus_reference, range(len(focus)), s=35, color=style["T"][0])
    right.set_yticks(range(len(focus)), [f"T({k}, 64)" for k in focus.K])
    right.margins(y=.2)
    right.invert_yaxis()
    right.set(title="Simultaneous 95% intervals", xlabel="Brier difference from M(10, 64) × 1,000")
    fig.savefig(out / "budget_route.pdf")

    fig, axes = panels()
    for ax, (vary, fixed, level, title, xlabel) in zip(
            axes, [("H", "K", 10, "Depth at K = 10", "Requested depth H (tokens)"),
                   ("K", "H", 64, "Width at H = 64", "Branches K")]):
        rows = grid.loc[grid[fixed] == level].sort_values(vary)
        for arm, (color, marker) in style.items():
            name = "brier_" + arm
            x = [i + (-.055 if arm == "M" else .055) for i in range(len(rows))]
            ax.vlines(x, rows[name + "_ci_low"], rows[name + "_ci_high"], lw=1.5, color=color)
            ax.plot(x, rows[name], color=color, marker=marker, ms=5, lw=1.4, label=arm)
        ax.set_xticks(range(len(rows)), rows[vary].astype(str))
        ax.set(title=title, xlabel=xlabel, ylabel="Brier score with pointwise 95% intervals")
        ax.legend(frameon=False)
    fig.savefig(out / "observation_sensitivity.pdf")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nodes", type=Path, nargs="+", required=True)
    p.add_argument("--predictions", type=Path, required=True, help="Crossfit output with --budget-grid")
    p.add_argument("--out", type=Path, required=True, help="Fresh directory for CSV files and plots")
    p.add_argument("--plot", action="store_true", help="Also write two PDF figures using Matplotlib")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output directory")
    reports = summarize_budgets(load_readouts(args.nodes, args.predictions))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in reports.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    if args.plot:
        plot_budgets(reports, args.out)


if __name__ == "__main__":
    main()
