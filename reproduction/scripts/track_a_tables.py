"""Track A result tables for Table 2, Andes (Fig. 16/17 column), Fig. 19 (mixed rates), Fig. 22 (Δt), Fig. 23
(conservativeness) and the Track B extensions, from analyze_runs.py outputs.

Every run is labelled clean/shared from its gpu_foreign.log (max foreign GPU memory > 0 MiB -> shared GPU).
Usage: track_a_tables.py --runs DIR:PROCESSED_DIR [DIR:PROCESSED_DIR ...] --out OUT_DIR [--only-clean]
"""
import argparse
import os

import numpy as np
import pandas as pd


def foreign_max(run_dir):
    p = os.path.join(run_dir, "gpu_foreign.log")
    if not os.path.isfile(p):
        return np.nan
    vals = [float(l.split()[1]) for l in open(p) if len(l.split()) > 1]
    return max(vals) if vals else 0.0


def load(pairs, only_clean):
    frames = []
    for pair in pairs:
        raw, proc = pair.split(":", 1) if ":" in pair[2:] else (pair, pair)
        m = pd.read_csv(os.path.join(proc, "run_metrics.csv"))
        r = pd.read_csv(os.path.join(proc, "request_metrics.csv"))
        m["foreign_mib"] = [foreign_max(os.path.join(raw, rid)) for rid in m.run_id]
        m["source"] = os.path.basename(os.path.normpath(raw))
        frames.append((m, r))
    m = pd.concat([f[0] for f in frames], ignore_index=True)
    r = pd.concat([f[1] for f in frames], ignore_index=True)
    m["extra_tag"] = m.extra_tag.fillna("")
    m["clean"] = m.foreign_mib == 0
    if only_clean:
        m = m[m.clean]
        r = r[r.run_id.isin(m.run_id)]
    return m, r


def agg(m, keys):
    g = m.groupby(keys).agg(
        reps=("rep", "size"), clean=("clean", "sum"),
        eff=("eff_tput", "mean"), eff_sd=("eff_tput", "std"), raw=("raw_tput", "mean"),
        completion_s=("duration_s", "mean"), completion_sd=("duration_s", "std"),
        ttft_mean=("mean_ttft_s", "mean"), ttft_p50=("p50_ttft_s", "mean"), ttft_p99=("p99_ttft_s", "mean"),
        rebuffer_mean_s=("mean_rebuffer_s", "mean"), stalled_reqs=("req_with_stall_100ms", "mean"))
    return g.reset_index()


def fmt(df, cols, f=".1f"):
    return df[cols].to_markdown(index=False, floatfmt=f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-clean", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m, r = load(a.runs, a.only_clean)
    m.to_csv(os.path.join(a.out, "runs_labelled.csv"), index=False)
    out = []
    cols = ["system", "reps", "clean", "completion_s", "completion_sd", "eff", "eff_sd", "raw", "ttft_mean",
            "ttft_p50", "ttft_p99", "rebuffer_mean_s", "stalled_reqs"]

    # Table 2
    t2s = ["tokenflow_trackb", "t2_nooffload", "t2_nowritethrough", "t2_nooverlap", "tokenflow", "sglang_chunked", "andes"]
    t2 = agg(m[(m.workload == "burst_long") & (m.extra_tag == "") & m.system.isin(t2s)], ["system"])
    if len(t2):
        t2["order"] = t2.system.map({s: i for i, s in enumerate(t2s)})
        t2 = t2.sort_values("order")
        base = t2[t2.system == "tokenflow_trackb"]
        if len(base):
            b = base.iloc[0]
            t2["completion_vs_full_%"] = 100 * (t2.completion_s / b.completion_s - 1)
            t2["eff_vs_full_%"] = 100 * (t2.eff / b.eff - 1)
        out.append("## Table 2 (burst long, 80 x 1024/2048, 20 tok/s)\n\n" +
                   fmt(t2, cols + [c for c in ("completion_vs_full_%", "eff_vs_full_%") if c in t2]))
        t2.to_csv(os.path.join(a.out, "table2.csv"), index=False)

    # Andes matrix (Fig. 16/17 workloads)
    an = agg(m[(m.extra_tag == "") & m.system.isin(["andes", "sglang_chunked", "tokenflow"])], ["workload", "system"])
    if len(an):
        ref = an[an.system == "sglang_chunked"].set_index("workload")
        an["eff_vs_sglang_chunked_%"] = [100 * (row.eff / ref.eff.get(row.workload, np.nan) - 1) for row in an.itertuples()]
        out.append("## Andes port vs SGLang (chunked) vs official TokenFlow\n\n" +
                   fmt(an, ["workload"] + cols + ["eff_vs_sglang_chunked_%"]))
        an.to_csv(os.path.join(a.out, "andes_matrix.csv"), index=False)

    # Fig. 19 mixed rates: per output-speed class
    mx = m[m.extra_tag == "mixed15x20"]
    if len(mx):
        rr = r[r.run_id.isin(mx.run_id)].merge(mx[["run_id", "system"]], on="run_id", suffixes=("", "_run"))
        sys_col = "system_run" if "system_run" in rr else "system"
        rows = []
        for (s, spd), g in rr.groupby([sys_col, "output_speed"]):
            row = dict(system=s, output_speed=spd, requests=len(g),
                       ttft_mean=g.ttft_s.mean(), ttft_p99=g.ttft_s.quantile(.99))
            for c in ("rebuffer_s", "gen_rate_tps"):
                if c in g:
                    row[c + "_mean"] = g[c].mean()
            rows.append(row)
        f19 = pd.DataFrame(rows)
        out.append("## Fig. 19 mixed output rates (40 % 15 tok/s, 60 % 20 tok/s), burst short\n\n" +
                   agg(mx, ["system"])[cols].to_markdown(index=False, floatfmt=".1f") + "\n\nPer rate class:\n\n" +
                   f19.to_markdown(index=False, floatfmt=".2f"))
        f19.to_csv(os.path.join(a.out, "fig19_per_rate.csv"), index=False)

    # Fig. 22 / 23 / extensions on the Track B TokenFlow
    tb = m[(m.system == "tokenflow_trackb") & (m.extra_tag != "") & (m.extra_tag != "mixed15x20")]
    if len(tb):
        g = agg(tb, ["workload", "extra_tag"]).rename(columns={"extra_tag": "variant"})
        out.append("## Track B TokenFlow: Δt (dt*), conservativeness (cons*), extensions (hyst150/aging4/combined)\n\n" +
                   fmt(g, ["workload", "variant"] + cols[1:]))
        g.to_csv(os.path.join(a.out, "trackb_variants.csv"), index=False)

    with open(os.path.join(a.out, "tables.md"), "w") as f:
        f.write("\n\n".join(out) + "\n")
    print("\n\n".join(out))


if __name__ == "__main__":
    main()
