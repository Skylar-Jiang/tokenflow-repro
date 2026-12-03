"""Summarize batch makespan, transfer mechanisms, and scheduler cost in §7.6."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

ORDERS = {
    "ablation": ["wall1000", "nooffload", "nowritethrough", "nooverlap"],
    "overhead": ["baseline", "wall1000"],
    "event-overhead": ["untraced-wall1000", "wall1000"],
}
LABELS = {
    "wall1000": "TokenFlow",
    "nooffload": "Offload off",
    "nowritethrough": "Write-Through off",
    "nooverlap": "Overlap off",
    "baseline": "SGLang",
    "untraced-wall1000": "TokenFlow, untraced",
}


def draw(data, stage, metrics, destination):
    labels = ORDERS[stage]
    selected = data[data.stage == stage].copy()
    if selected.empty:
        return
    table = selected.groupby("group")[list(metrics)].agg(["count", "mean", "std"]).reindex(labels)
    table.to_csv(destination / f"{stage}-statistics.csv")
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.8 * len(metrics), 4), layout="constrained")
    for axis, (name, label) in zip(axes, metrics.items(), strict=True):
        values = selected.pivot(index="repeat", columns="group", values=name).reindex(columns=labels)
        for row in values.itertuples(index=False, name=None):
            axis.plot(range(len(labels)), row, ".-", alpha=.42)
        axis.plot(range(len(labels)), values.mean(), "o", color="black", label="Mean")
        axis.set_xticks(range(len(labels)), [LABELS[k] for k in labels], rotation=25, ha="right")
        axis.set_ylabel(label)
    axes[0].legend()
    fig.savefig(destination / f"{stage}-paired.png", dpi=155)
    plt.close(fig)


def analyze(session):
    path = session / "analysis"
    data = pd.read_csv(path / "per-run.csv")
    data["h2d_mib"] = data["h2d_bytes"] / 2**20
    data["d2h_mib"] = data["d2h_bytes"] / 2**20
    draw(data, "ablation", {
        "duration_s": "Batch makespan (s)",
        "h2d_mib": "Host to device (MiB)",
        "d2h_mib": "Device to host (MiB)",
        "overlap_gpu_ms": "GPU copy overlap (ms)",
    }, path)
    draw(data, "overhead", {
        "prefill_mean_ms": "Mean prefill scheduling (ms)",
        "prefill_p95_ms": "P95 prefill scheduling (ms)",
    }, path)
    draw(data, "event-overhead", {
        "duration_s": "Batch makespan (s)",
        "p99_ttft_s": "P99 TTFT (s)",
    }, path)
    copy_table = dict()
    for kind in ("ablation-retry", "ablation"):
        gate = session / "control" / f"{kind}-mechanisms.json"
        if gate.exists():
            copy_table[kind] = json.loads(gate.read_text())["checks"]
    (path / "ablation-checks.json").write_text(json.dumps(copy_table, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    analyze(parser.parse_args().session)
