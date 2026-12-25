"""Pillar test: which added features help which target?

python pillar_test.py                  run the test with the saved features
python pillar_test.py --splits 3       quick check
python pillar_test.py --images FOLDER  extract the 26 features from the PNG files first
"""
import argparse
from pathlib import Path

import pandas as pd

from pillar_experiment import TARGETS, run_all, summarize, verdict
from pillar_features import PILLARS, extract_all

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "pillar_features.csv"
RESULTS = HERE / "results"


def main():
    parser = argparse.ArgumentParser(description="Compare base features with four added pillars.")
    parser.add_argument("--splits", type=int, default=20, help="number of repeated splits")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--images", help="folder with the PNG files, to extract the features again")
    args = parser.parse_args()
    if args.splits < 2:
        parser.error("--splits must be at least 2")

    table = pd.read_csv(DATA)
    RESULTS.mkdir(exist_ok=True)
    if args.images:
        print("Extracting features from the images")
        table = extract_all(table, args.images)
        table.to_csv(RESULTS / "pillar_features_extracted.csv", index=False)

    print(f"{len(table)} screenshots, 59 base features, "
          f"{sum(map(len, PILLARS.values()))} added features, {args.splits} splits")
    runs = run_all(table, args.splits, args.targets)
    summary = summarize(runs)
    summary["verdict"] = [verdict(row, args.splits) for _, row in summary.iterrows()]
    for target, part in summary.groupby("target", sort=False):
        print(f"\n{target}\n  {'set':<6}{'Macro F1':>10}{'accuracy':>10}{'change':>9}{'wins':>8}")
        for row in part.itertuples():
            wins = "" if row.set == "base" else f"{row.wins}/{args.splits}"
            change = "" if row.set == "base" else f"{row.change:+.2f}"
            print(f"  {row.set:<6}{row.f1:>10.2f}{row.acc:>10.2f}{change:>9}{wins:>8}  {row.verdict}")

    # Quick checks get their own files, so they never replace the full results.
    full = args.splits == 20 and args.targets == TARGETS
    suffix = "" if full else "_partial"
    runs.to_csv(RESULTS / f"pillar_runs{suffix}.csv", index=False)
    summary.to_csv(RESULTS / f"pillar_summary{suffix}.csv", index=False)
    print(f"\nSaved: results/pillar_summary{suffix}.csv and results/pillar_runs{suffix}.csv")


if __name__ == "__main__":
    main()
