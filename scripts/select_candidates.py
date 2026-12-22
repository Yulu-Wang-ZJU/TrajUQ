"""Select saved TriviaQA answers using the Appendix I protocol."""
import argparse
import json
from pathlib import Path

from trajuq.candidate_selection import METHODS, choose, read_candidates, summarize


def plot_rates(table, path, meta):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(6.3, 1.3 + .5 * len(table)), layout="constrained")
    ax = figure.subplots()
    ax.set_title(f"{meta['questions']} questions · {meta['models']} models · {len(meta['folds'])} folds",
                 fontsize=10, pad=10)
    colors = ["#007568" if m == METHODS["trajuq"] else "#597694" for m in table.method]
    bars = ax.barh(table.method, table.failure_pct, color=colors, height=.58)
    ax.bar_label(bars, fmt="%.2f%%", padding=5)
    ax.set_xlim(0, max(10, 1.2 * table.failure_pct.max()))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dee4e8", linewidth=.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Final-answer failure on TriviaQA")
    figure.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path, help="CSV from scripts.crossfit --candidates")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--plot", action="store_true", help="Also render the failure rates as a PDF")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    data = read_candidates(args.candidates)
    choices, risk = choose(data)
    pooled, models, contrasts = summarize(risk)
    meta = dict(dataset="triviaqa", position="P025", models=data.model.nunique(),
                questions=data.question.nunique(), pools=len(risk), candidates_per_pool=10,
                folds=sorted(data.outer_fold.unique().tolist()), methods=list(risk.columns),
                final_checkpoint=64, bootstrap_unit="question", draws=2000, seed=20260815,
                interval="descriptive paired 95% percentile", plot=args.plot)
    args.out.mkdir(parents=True, exist_ok=False)
    choices.to_csv(args.out / "choices.csv", index=False)
    risk.to_csv(args.out / "pool_failures.csv")
    pooled.to_csv(args.out / "triviaqa_selection.csv", index=False)
    models.to_csv(args.out / "triviaqa_selection_by_model.csv", index=False)
    contrasts.to_csv(args.out / "contrasts.csv", index=False)
    if args.plot:
        plot_rates(pooled, args.out / "triviaqa_selection.pdf", meta)
    (args.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(f"Wrote selection summaries for {len(risk)} pools to {args.out}")


if __name__ == "__main__":
    main()
