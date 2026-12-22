"""Screen held-out prefixes at matched within-stratum coverage."""
import argparse
from pathlib import Path

from trajuq.reporting import load_readouts
from trajuq.screening import outcome_composition, screen


def _plot(rates, path):
    from matplotlib.figure import Figure

    protocols = rates.protocol.unique()
    fig = Figure(figsize=(5.0 * len(protocols), 3.8), layout="constrained")
    axes = fig.subplots(1, len(protocols), sharey=True, squeeze=False)[0]
    colors = {"M": "#374151", "M2": "#b86519", "T": "#00786b"}
    titles = {"fixed": "Fixed reference · lower-budget T", "nested": "Nested tuning · reference budget"}
    for ax, protocol in zip(axes, protocols):
        panel = rates[rates.protocol == protocol]
        ax.axvline(50, color="#788492", linestyle=":", linewidth=1.2)
        for arm, group in panel.groupby("arm", sort=False):
            x = group.coverage_pct.to_numpy()
            y = group.failure_pct.to_numpy()
            k, h = group[["K", "H"]].iloc[0]
            ax.fill_between(x, group.ci_low_pct.to_numpy(), group.ci_high_pct.to_numpy(),
                            color=colors[arm], alpha=0.13, linewidth=0)
            ax.plot(x, y, marker="o", markersize=3, color=colors[arm], label=f"{arm}({k},{h})")
        ax.set(title=titles[protocol], xlabel="Coverage (%)", xticks=sorted(panel.coverage_pct.unique()))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("Retained failure rate (%)")
    scope = rates.iloc[0]
    kind = "Synthetic inputs" if scope.is_smoke else "Held-out predictions"
    fig.suptitle(f"{kind} · {scope.questions} questions · {scope.nodes} model–task pairs", fontsize=11)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", nargs="+", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="Completed crossfit directory")
    parser.add_argument("--protocol", choices=("fixed", "nested", "both"), default="both")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--plot", action="store_true", help="Also write screening.pdf using matplotlib")
    parser.add_argument("--outcomes", action="store_true",
                        help="Add C.3 class shares and G.1 nested Brier contributions using parse counts")
    args = parser.parse_args()
    if args.outcomes and args.protocol == "fixed":
        parser.error("--outcomes requires --protocol nested or both")
    if args.out.exists():
        parser.error("Choose a new output directory")
    if args.plot:
        from importlib.util import find_spec
        if find_spec("matplotlib") is None:
            parser.error("Install matplotlib for --plot or omit the flag for CSV output")
    table = load_readouts(args.nodes, args.predictions, include_unparsed=args.outcomes)
    rates, contrasts = screen(table, args.protocol)
    if args.outcomes:
        composition = outcome_composition(table)
    args.out.mkdir(parents=True, exist_ok=False)
    rates.to_csv(args.out / "screening_rates.csv", index=False)
    contrasts.to_csv(args.out / "screening_contrasts.csv", index=False)
    if args.outcomes:
        composition.to_csv(args.out / "outcome_composition.csv", index=False)
    if args.plot:
        _plot(rates, args.out / "screening.pdf")
    print("Wrote screening results to", args.out)


if __name__ == "__main__":
    main()
