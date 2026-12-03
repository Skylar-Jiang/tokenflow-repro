"""Plot the matched uniform-rate and reschedule-interval comparisons."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd


def draw(data, x, label, path):
    fields = {"eff_tput": "Effective output (tokens/s)", "p99_ttft_s": "P99 TTFT (s)"}
    fig, axes = plt.subplots(1, len(fields), figsize=(9, 4), layout="constrained")
    for axis, (name, unit) in zip(axes, fields.items(), strict=True):
        for group, rows in data.groupby("group"):
            stats = rows.groupby(x)[name].agg(["mean", "std"])
            axis.errorbar(stats.index, stats["mean"], yerr=stats["std"], marker="o", capsize=4,
                          label=group)
        axis.set(xlabel=label, ylabel=unit, xticks=sorted(data[x].unique()))
    axes[0].legend()
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main(path):
    runs = pd.read_csv(path / "per-run.csv")
    rates = pd.concat([runs[(runs.stage == "controlled") & (runs.workload == "short")],
                       runs[(runs.stage == "rates") & runs.workload.isin(["speed25", "speed30"])]])
    rates["target"] = rates.workload.map({"short": 20, "speed25": 25, "speed30": 30})
    if not rates.empty:
        draw(rates, "target", "Target generation rate (tokens/s)", path / "uniform-rates.png")
    intervals = runs[(runs.stage == "sensitivity") & runs.group.isin(
        ["wall500", "wall1000", "wall1500"])].copy()
    intervals["interval_s"] = intervals.group.map({"wall500": .5, "wall1000": 1., "wall1500": 1.5})
    intervals["group"] = "TokenFlow"
    if not intervals.empty:
        draw(intervals, "interval_s", "Reschedule interval (s)", path / "reschedule-interval.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    main(parser.parse_args().session / "analysis")
