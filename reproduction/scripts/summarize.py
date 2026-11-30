"""Aggregate run_metrics.csv -> summary tables (mean ± std over repetitions, % change vs a baseline system).
Writes <out>/summary_<name>.csv and .md."""
import argparse
from pathlib import Path

import pandas as pd

METRICS = [("eff_tput", "Eff. thpt (tok/s)", +1), ("raw_tput", "Raw thpt (tok/s)", +1),
           ("mean_ttft_s", "Mean TTFT (s)", -1), ("p50_ttft_s", "P50 TTFT (s)", -1), ("p99_ttft_s", "P99 TTFT (s)", -1),
           ("mean_itl_ms", "Mean ITL (ms)", -1), ("total_rebuffer_s", "Client stall (s, sum)", -1),
           ("req_with_stall_100ms", "Req. with stall>100ms", -1), ("frac_req_below_rate", "Frac. req. gen<rate", -1),
           ("n_success", "Completed", +1), ("n_failed", "Failed", -1), ("total_output_tokens", "Output tokens", +1),
           ("gpu_mem_peak_mib", "GPU mem peak (MiB)", -1), ("server_rss_peak_mib", "Server RSS peak (MiB)", -1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="stage4")
    ap.add_argument("--baseline", default="sglang")
    ap.add_argument("--group", nargs="+", default=["workload"])
    a = ap.parse_args()
    d = pd.read_csv(a.metrics_csv)
    rows = []
    for keys, g in d.groupby(a.group + ["system"]):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(a.group + ["system"], keys), reps=len(g))
        for m, _, _ in METRICS:
            if m in g:
                row[m + "_mean"] = g[m].mean()
                row[m + "_std"] = g[m].std(ddof=1) if len(g) > 1 else float("nan")
        rows.append(row)
    s = pd.DataFrame(rows)
    for m, _, _ in METRICS:
        if m + "_mean" not in s:
            continue
        base = s[s.system == a.baseline].set_index(a.group)[m + "_mean"]
        s[m + "_vs_" + a.baseline + "_pct"] = s.apply(
            lambda r: 100.0 * (r[m + "_mean"] / base.get(tuple(r[k] for k in a.group) if len(a.group) > 1 else r[a.group[0]]) - 1)
            if base.get(tuple(r[k] for k in a.group) if len(a.group) > 1 else r[a.group[0]], 0) not in (0, None) else float("nan"), axis=1)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / f"summary_{a.name}.csv", index=False)
    # markdown: main metrics with ± and % vs baseline
    lines = []
    for wl, g in s.groupby(a.group):
        wl = wl if isinstance(wl, str) else "/".join(map(str, wl))
        lines.append(f"\n### {wl}\n")
        cols = [c for c in METRICS if c[0] + "_mean" in g]
        lines.append("| system | reps | " + " | ".join(lab for _, lab, _ in cols) + " |")
        lines.append("| --- | ---: | " + " | ".join("---:" for _ in cols) + " |")
        for _, r in g.iterrows():
            cells = []
            for m, _, _ in cols:
                mean, std = r[m + "_mean"], r.get(m + "_std")
                pct = r.get(m + "_vs_" + a.baseline + "_pct")
                c = f"{mean:.1f}" + (f" ± {std:.1f}" if pd.notna(std) else "")
                if r["system"] != a.baseline and pd.notna(pct) and m not in ("n_success", "n_failed", "total_output_tokens"):
                    c += f" ({pct:+.1f}%)"
                cells.append(c)
            lines.append(f"| {r['system']} | {int(r['reps'])} | " + " | ".join(cells) + " |")
    (out / f"summary_{a.name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
