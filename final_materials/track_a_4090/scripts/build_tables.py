#!/usr/bin/env python3
"""Rebuild every table used by the Track A (RTX 4090) report from the repository's result files.

Run from anywhere:  python final_materials/track_a_4090/scripts/build_tables.py
Inputs : reproduction/results/** (in Git); optionally ../data_raw_track_a/unpacked/** (raw traces outside Git, used
         only for the Fixed-TokenFlow scheduler counters and the Nsight GPU-timeline summaries).
Outputs: final_materials/track_a_4090/tables/*.csv and tables/ALL_TABLES.md.

Every relative change is recomputed here from the per-system means (not copied from older notes):
    delta_% = 100 * (x_system / x_reference - 1)
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTDIR = HERE.parent / "tables"
REPO = HERE.parents[2]
RES = REPO / "reproduction" / "results"
RAW = REPO.parent / "data_raw_track_a" / "unpacked"
OUTDIR.mkdir(parents=True, exist_ok=True)

MD: list[str] = []


def pct(a, b):
    return 100.0 * (a / b - 1.0) if b not in (0, None) and pd.notna(b) and pd.notna(a) else np.nan


def save(df: pd.DataFrame, name: str, title: str, source: str):
    df = df.copy()
    df.to_csv(OUTDIR / f"{name}.csv", index=False, float_format="%.4g")
    MD.append(f"## {name}: {title}\n\nSource: {source}\n\n" + df.to_markdown(index=False, floatfmt=".4g") + "\n")
    print(f"[table] {name}: {len(df)} rows")


def runs_mean(df, keys=("workload", "system"), cols=None):
    cols = cols or [c for c in df.columns if df[c].dtype.kind in "fi" and c not in keys and c != "rep"]
    g = df.groupby(list(keys))
    m = g[cols].mean().add_suffix("")
    s = g[cols].std(ddof=1).add_suffix("_sd")
    n = g.size().rename("reps")
    out = pd.concat([n, m, s], axis=1).reset_index()
    return out


# ------------------------------------------------------------------------------------------------------------------
# T01  Fig. 2 motivation (official SGLang, burst-size scan)
# ------------------------------------------------------------------------------------------------------------------
f2 = pd.read_csv(RES / "r3_fig2" / "fig2_summary.csv")
f2 = f2[["system", "burst", "reps", "ttft_mean", "ttft_p99", "ttft_over_target", "speed_mean", "speed_p10",
         "unread_at_finish", "raw_tput", "eff_tput"]]
save(f2, "T01_fig2_motivation", "SGLang / SGLang-chunked under bursts of N requests (512/1024 tok, 20 tok/s reader)",
     "reproduction/results/r3_fig2/fig2_summary.csv (job 1937248, node wqd10nba08g4, official tree, 3 reps)")

# ------------------------------------------------------------------------------------------------------------------
# T02/T03  Official TokenFlow on the controlled workloads (Fig. 16/17, Table 1): lab and dedicated HPC 4090
# ------------------------------------------------------------------------------------------------------------------
COLS = ["eff_tput_mean", "eff_tput_std", "raw_tput_mean", "mean_ttft_s_mean", "p50_ttft_s_mean", "p99_ttft_s_mean",
        "total_rebuffer_s_mean"]


def official_matrix(path, label):
    s = pd.read_csv(path)
    s = s[["workload", "system", "reps"] + COLS].copy()
    rows = []
    for wl, g in s.groupby("workload"):
        ref = g[g.system == "sglang"].iloc[0]
        refc = g[g.system == "sglang_chunked"]
        refc = refc.iloc[0] if len(refc) else None
        for _, r in g.iterrows():
            d = r.to_dict()
            d["eff_vs_sglang_%"] = pct(r.eff_tput_mean, ref.eff_tput_mean)
            d["raw_vs_sglang_%"] = pct(r.raw_tput_mean, ref.raw_tput_mean)
            d["mean_ttft_vs_sglang_%"] = pct(r.mean_ttft_s_mean, ref.mean_ttft_s_mean)
            d["p99_ttft_vs_sglang_%"] = pct(r.p99_ttft_s_mean, ref.p99_ttft_s_mean)
            d["eff_vs_chunked_%"] = pct(r.eff_tput_mean, refc.eff_tput_mean) if refc is not None else np.nan
            d["platform"] = label
            rows.append(d)
    return pd.DataFrame(rows)


lab = official_matrix(RES / "stage4" / "processed" / "summary_stage4_all.csv", "lab 48GB 4090, KV capped to 24GB (37225 tok)")
save(lab, "T02_official_table1_lab", "Official TokenFlow + ablation controls, lab RTX 4090 (24 GB-equivalent KV), 3 reps",
     "reproduction/results/stage4/processed/summary_stage4_all.csv (2026-12-01, GPU0 PCIe x16, code 2f2ec646a)")
hpc = official_matrix(RES / "hpc4090" / "processed" / "summary_hpc4090.csv", "dedicated 24GB 4090 (Paratera), KV 37215")
save(hpc, "T03_official_table1_hpc", "Official TokenFlow vs SGLang / chunked / priority-only, dedicated 24 GB RTX 4090, 3 reps",
     "reproduction/results/hpc4090/processed/summary_hpc4090.csv (jobs 1907914 + 1912173)")

# paper vs ours
paper = {  # numbers printed in the paper (RTX 4090 rows, text of §7.3); per-workload values are not printed
    "burst: eff. thpt gain (max)": 52.9, "burst: P99 TTFT reduction (max)": -80.2, "burst: mean TTFT reduction (max)": -48.4,
    "poisson: eff. thpt gain (4090)": 82.5}
h = hpc.set_index(["workload", "system"])
l = lab.set_index(["workload", "system"])
cmp_rows = []
for wl in ["burst_short", "burst_long", "poisson2", "poisson4"]:
    for plat, t in (("HPC", h), ("lab", l)):
        r = t.loc[(wl, "tokenflow")]
        cmp_rows.append(dict(workload=wl, platform=plat, eff_vs_sglang=r["eff_vs_sglang_%"],
                             eff_vs_chunked=r["eff_vs_chunked_%"], mean_ttft_vs_sglang=r["mean_ttft_vs_sglang_%"],
                             p99_ttft_vs_sglang=r["p99_ttft_vs_sglang_%"], raw_vs_sglang=r["raw_vs_sglang_%"]))
cmpdf = pd.DataFrame(cmp_rows)
save(cmpdf, "T04_official_vs_paper", "Official TokenFlow relative to SGLang (no chunk) and SGLang-chunked; paper: "
     + "; ".join(f"{k} {v:+.1f} %" for k, v in paper.items()), "T02, T03; paper §7.3")

# ------------------------------------------------------------------------------------------------------------------
# T05 Andes (Track B port) matrix; T06 BurstGPT 180 s official; T07 20 min
# ------------------------------------------------------------------------------------------------------------------
andes = pd.read_csv(RES / "hpc_p2" / "tables" / "andes_matrix.csv")
save(andes[["workload", "system", "reps", "eff", "eff_sd", "raw", "completion_s", "ttft_mean", "ttft_p50", "ttft_p99",
            "rebuffer_mean_s", "eff_vs_sglang_chunked_%"]], "T05_andes_matrix",
     "Andes v1 (Track B port, unmodified) vs SGLang-chunked vs official TokenFlow, dedicated 4090, 3 reps",
     "reproduction/results/hpc_p2/tables/andes_matrix.csv (Andes: job 1925390; references: 1907914/1912173)")

bg = pd.read_csv(RES / "hpc_burst" / "analysis" / "summary.csv")
bgs = pd.read_csv(RES / "hpc_burst" / "analysis_samenode" / "summary.csv")
bg["set"] = "formal (2 nodes, 3 reps)"
bgs["set"] = "same-node control (1 rep)"
bgall = pd.concat([bg, bgs])[["set", "workload", "system", "reps", "eff", "eff_sd", "raw", "ttft_mean", "ttft_p50",
                              "ttft_p99", "rebuf_mean", "stalled", "decode_retr", "prio_preempt", "waiting_max", "kv_max",
                              "eff_vs_chunked_%"]]
save(bgall, "T06_burstgpt180_official", "BurstGPT 180 s windows A/B at original timing, official systems",
     "reproduction/results/hpc_burst/analysis{,_samenode}/summary.csv (jobs 1926xxx, 1926602)")

b20 = pd.read_csv(RES / "r3_burst20" / "summary.csv")
b20["set"] = "official set, job 1937251, node wqd10naf05g8"
b20f = pd.read_csv(RES / "r3_burst20fix" / "summary.csv")
b20f["set"] = "fix set, job 1944399, node wqd10nba07g5"
b20all = pd.concat([b20, b20f])
rows = []
for st, g in b20all.groupby("set"):
    ref = g[g.system == "sglang_chunked"].iloc[0]
    for _, r in g.iterrows():
        d = r[["set", "system", "eff", "raw", "ttft_mean", "ttft_p50", "ttft_p99", "rebuf_mean", "stalled",
               "decode_retr", "prio_preempt", "waiting_max"]].to_dict()
        d["eff_vs_chunked_%"] = pct(r.eff, ref.eff)
        d["p99_ttft_vs_chunked_%"] = pct(r.ttft_p99, ref.ttft_p99)
        rows.append(d)
save(pd.DataFrame(rows), "T07_burstgpt20min", "BurstGPT window B, 20 min, original timing, 1 replay per system",
     "reproduction/results/r3_burst20/summary.csv, r3_burst20fix/summary.csv")

# ------------------------------------------------------------------------------------------------------------------
# T08 Fig. 6 mechanism: official (P0, 72+6 runs) and Fixed TokenFlow (v2 count cap, v4 mem/memtight)
# ------------------------------------------------------------------------------------------------------------------
p0 = pd.read_csv(RES / "p0_fig6" / "fig6_summary.csv")
p0 = p0[["cap", "system", "reps", "early_ttft_mean", "late_ttft_mean", "late_ttft_max", "early_stall_s", "late_stall_s",
         "preempt", "retract", "admit_no_token", "victims_resumed_in_time", "n_victims", "server_minus_client_median"]]
save(p0, "T08a_fig6_official", "Fig. 6 directed test, official tree and diagnostic variants (lab GPU1, 3 reps)",
     "reproduction/results/p0_fig6/fig6_summary.csv")
v4 = pd.read_csv(RES / "r3_fig6_v4" / "fig6_summary.csv")
v2 = pd.read_csv(RES / "r3_fig6_v2" / "fig6_summary.csv")
v2c = v2[v2.cap == "count"].copy()
v2c["source"] = "r3_fig6_v2 (job 1937411, tree tffix_ac892eaf5, pre-I11)"
v4["source"] = "r3_fig6_v4 (job 1939795, tree tffix_a6891546a, I12)"
keep = ["source", "cap", "system", "reps", "early_ttft_mean", "late_ttft_mean", "late_ttft_max", "early_stall_s",
        "late_stall_s", "makespan_s", "preempt", "retract", "d2h_tokens", "h2d_tokens", "n_victims",
        "victims_resumed_in_time"]
f6 = pd.concat([v2c[[c for c in keep if c in v2c.columns]], v4[[c for c in keep if c in v4.columns]]])
save(f6, "T08b_fig6_fixed", "Fig. 6 directed test with Fixed TokenFlow (dedicated 4090, 3 reps)",
     "reproduction/results/r3_fig6_v2, r3_fig6_v4")

# ------------------------------------------------------------------------------------------------------------------
# T09 consumption rates: official (Fig. 20 lab, Fig. 19 HPC) and fix (rates2, mixed innov2)
# ------------------------------------------------------------------------------------------------------------------
ext = pd.read_csv(RES / "stage6" / "processed" / "summary_ext.csv")
st4 = pd.read_csv(RES / "stage4" / "processed" / "summary_stage4_all.csv")
rows = []
for rate, tag in ((20, None), (25, "spd25"), (30, "spd30")):
    for sysname in ("sglang", "tokenflow"):
        if tag is None:
            r = st4[(st4.workload == "burst_short") & (st4.system == sysname)].iloc[0]
        else:
            r = ext[(ext.extra_tag == tag) & (ext.system == sysname)].iloc[0]
        rows.append(dict(set="official (lab)", rate=rate, system=sysname, eff=r.eff_tput_mean, eff_sd=r.eff_tput_std))
r2 = pd.read_csv(RES / "r3_rates" / "rates2_runs.csv")
p1b2 = pd.read_csv(RES / "r3_table1" / "p1b2_runs.csv")
for rate in (20, 25, 30):
    for sysname in ("sglang_chunked", "tf_fix"):
        if rate == 20:
            g = p1b2[(p1b2.workload == "burst_short") & (p1b2.system == sysname)]
            setname = "fix (HPC, job r3_p1b2, node wqd10naf05g7)"
        else:
            g = r2[(r2.workload == "burst_short") & (r2.system == f"{sysname}:r{rate}")]
            setname = "fix (HPC, job r3_rates2, node wqd10nba08g4)"
        if len(g):
            rows.append(dict(set=setname, rate=rate, system=sysname, eff=g.eff_tput.mean(), eff_sd=g.eff_tput.std(ddof=1),
                             mean_ttft=g.mean_ttft_s.mean(), reps=len(g)))
rates = pd.DataFrame(rows)
rates["gain_%"] = np.nan
for (st, rate), g in rates.groupby(["set", "rate"]):
    base = g[g.system.isin(["sglang", "sglang_chunked"])]
    if len(base):
        b = base.eff.iloc[0]
        rates.loc[g.index, "gain_%"] = [pct(x, b) for x in g.eff]
save(rates, "T09a_rates", "Burst-short at 20/25/30 tok/s (paper Fig. 20)",
     "stage4+stage6 summaries (official, lab); r3_table1/p1b2_runs.csv + r3_rates/rates2_runs.csv (fix)")

f19 = pd.read_csv(RES / "hpc_p2" / "tables" / "fig19_per_rate.csv")
save(f19, "T09b_fig19_official", "Mixed rates (40 % at 15, 60 % at 20 tok/s), official systems, per-rate class",
     "reproduction/results/hpc_p2/tables/fig19_per_rate.csv (job 1925390)")
mix = pd.read_csv(RES / "r3_innov_burst" / "innov2_mixed_summary.csv")
save(mix, "T09c_mixed_fix", "Mixed rates (50 % at 15, 50 % at 20 tok/s) and BurstGPT 180 s, fix variants, 2 reps",
     "reproduction/results/r3_innov_burst/innov2_mixed_summary.csv (job 1939791, node wqd10nba08g6, tree tffix_a6891546a)")

# ------------------------------------------------------------------------------------------------------------------
# T10 Table 2: paper, official/Track-B tree (HPC + lab), Fixed TokenFlow
# ------------------------------------------------------------------------------------------------------------------
t2h = pd.read_csv(RES / "hpc_t2" / "tables" / "table2.csv")
t2l = pd.read_csv(RES / "table2_clean" / "tables" / "table2.csv")
t2h["platform"] = "HPC x16 (job 1925389)"
t2l["platform"] = "lab GPU1 x4 (clean runs)"
t2o = pd.concat([t2h, t2l])[["platform", "system", "reps", "clean", "eff", "eff_sd", "completion_s", "completion_sd",
                             "ttft_mean", "completion_vs_full_%", "eff_vs_full_%"]]
save(t2o, "T10a_table2_official", "Table 2 ablation on Track B paper-adapted TokenFlow (burst_long, 3 reps)",
     "reproduction/results/hpc_t2/tables/table2.csv, table2_clean/tables/table2.csv")

rows = [dict(variant="full", paper_completion_s=66.00), dict(variant="w/o offload", paper_completion_s=127.28),
        dict(variant="w/o write-through", paper_completion_s=82.76), dict(variant="w/o load-evict overlap", paper_completion_s=74.43)]
paperT2 = pd.DataFrame(rows)
paperT2["paper_completion_vs_full_%"] = [pct(x, 66.0) for x in paperT2.paper_completion_s]


def fixsum(name):
    return pd.read_csv(RES / "r3_table1" / f"{name}_runs.csv")


rows = []
specs = [  # (variant, job file, workload, system, reference system in the same file)
    ("w/o offload", "t2fix3", "burst_short", "tf_fix_nooffload"), ("w/o offload", "t2fix3", "burst_long", "tf_fix_nooffload"),
    ("w/o load-evict overlap", "t2fix4", "burst_short", "tf_fix_serialio"),
    ("w/o load-evict overlap", "t2fix4", "burst_long", "tf_fix_serialio"),
    ("write-back (w/o write-through)", "t2fix4", "burst_short", "tf_fix_wb"),
    ("write-back (w/o write-through)", "t2wb5", "burst_long", "tf_fix_wb")]
for var, job, wl, sysn in specs:
    d = fixsum(job)
    a = d[(d.workload == wl) & (d.system == sysn)]
    f = d[(d.workload == wl) & (d.system == "tf_fix")]
    rows.append(dict(variant=var, workload=wl, job=job, host=a.host.iloc[0], reps=len(a),
                     full_eff=f.eff_tput.mean(), full_eff_sd=f.eff_tput.std(ddof=1), var_eff=a.eff_tput.mean(),
                     var_eff_sd=a.eff_tput.std(ddof=1), eff_vs_full_pct=pct(a.eff_tput.mean(), f.eff_tput.mean()),
                     full_completion_s=f.duration_s.mean(), var_completion_s=a.duration_s.mean(),
                     completion_vs_full_pct=pct(a.duration_s.mean(), f.duration_s.mean()),
                     full_mean_ttft=f.mean_ttft_s.mean(), var_mean_ttft=a.mean_ttft_s.mean(),
                     ttft_vs_full_pct=pct(a.mean_ttft_s.mean(), f.mean_ttft_s.mean())))
t2f = pd.DataFrame(rows)
save(t2f, "T10b_table2_fixed", "Table 2 ablation on Fixed TokenFlow (same-job tf_fix reference, 3 reps each). "
     "Completion time = duration_s (makespan) as in the paper; effective throughput listed separately",
     "reproduction/results/r3_table1/t2fix3_runs.csv, t2fix4_runs.csv, t2wb5_runs.csv")
save(paperT2, "T10c_table2_paper", "Paper Table 2 (completion time, RTX 4090 setting (b))", "paper Table 2")

# ------------------------------------------------------------------------------------------------------------------
# T11 sensitivity: Track B tree (official-style, Δt / conservativeness) and Fixed TokenFlow (sens2)
# ------------------------------------------------------------------------------------------------------------------
tb = pd.read_csv(RES / "hpc_p2" / "tables_p1final" / "trackb_variants.csv")
tbase = pd.read_csv(RES / "hpc_p2" / "tables" / "trackb_variants.csv")
save(pd.concat([tbase.assign(set="job 1925390 (Δt sweep, baseline)"), tb.assign(set="job 1926088 (cons, extensions)")]),
     "T11a_sens_trackb_tf", "Track B paper-adapted TokenFlow: Δt 0.5/1/1.5 s, conservativeness 2/20, hyst150/aging4/combined",
     "reproduction/results/hpc_p2/tables{,_p1final}/trackb_variants.csv")
s2 = pd.read_csv(RES / "r3_sens" / "sens2_runs.csv")
s2m = runs_mean(s2, cols=["eff_tput", "raw_tput", "mean_ttft_s", "p99_ttft_s", "total_rebuffer_s", "duration_s"])
s2m["eff_vs_default_%"] = np.nan
for wl, g in s2m.groupby("workload"):
    b = g[g.system == "tf_fix"].eff_tput.iloc[0]
    bt = g[g.system == "tf_fix"].mean_ttft_s.iloc[0]
    s2m.loc[g.index, "eff_vs_default_%"] = [pct(x, b) for x in g.eff_tput]
    s2m.loc[g.index, "ttft_vs_default_%"] = [pct(x, bt) for x in g.mean_ttft_s]
s2m["note"] = s2m.system.map({"tf_fix": "default: mu=2 (official server default), dt=1 s",
                              "tf_fix:cons2": "explicit mu=2 = same config as default (duplicate -> noise estimate)",
                              "tf_fix:cons05": "mu=0.5", "tf_fix:cons4": "mu=4", "tf_fix:dt025": "dt=0.25 s",
                              "tf_fix:dt4": "dt=4 s"})
save(s2m, "T11b_sens_fixed", "Fixed TokenFlow sensitivity (2 reps, node wqd10nba08g4, pre-I12 tree tffix_75c994771). "
     "NOTE: effective mu of the default is 2.0 (from server-arg default), verified in the trace config",
     "reproduction/results/r3_sens/sens2_runs.csv; raw configs data_raw_track_a/unpacked/r3_sens2/_servers/*/tf_fix_trace.jsonl")

# ------------------------------------------------------------------------------------------------------------------
# T12 overhead
# ------------------------------------------------------------------------------------------------------------------
oh = pd.read_csv(RES / "r3_overhead" / "overhead_summary.csv")
oh["policy_over_model_step_%"] = 100 * oh.policy_per_busy_iteration_us / (oh.run_batch_mean_ms * 1000)
save(oh, "T12_overhead", "Scheduler overhead per busy iteration (job 1937432, timers on)",
     "reproduction/results/r3_overhead/overhead_summary.csv")

# ------------------------------------------------------------------------------------------------------------------
# T13 Table 1 with Fixed TokenFlow and Sync-Evict (one node: wqd10naf05g7) + official from its own node
# ------------------------------------------------------------------------------------------------------------------
p1c = pd.read_csv(RES / "r3_table1" / "p1c_runs.csv")
p1o = pd.read_csv(RES / "r3_table1" / "p1_official_runs.csv")
cols = ["eff_tput", "raw_tput", "mean_ttft_s", "p99_ttft_s", "total_rebuffer_s", "req_with_stall_100ms", "duration_s"]
p1b2_ok = p1b2[p1b2.system.isin(["sglang_chunked", "tf_fix", "tf_fix_hyst"])]
p1b2_ok = p1b2_ok.assign(system=p1b2_ok.system.replace({"tf_fix": "tf_fix_preI12", "tf_fix_hyst": "tf_fix_hyst_preI12"}))
p1o2 = p1o.assign(system=p1o.system.replace({"sglang_chunked": "sglang_chunked@official_node"}))
allr = pd.concat([p1b2_ok, p1c, p1o2])
t13 = runs_mean(allr, cols=cols)
t13["host"] = t13.apply(lambda r: allr[(allr.workload == r.workload) & (allr.system == r.system)].host.iloc[0], axis=1)
for wl, g in t13.groupby("workload"):
    ch = g[g.system == "sglang_chunked"].iloc[0]
    chn = g[g.system == "sglang_chunked@official_node"].iloc[0]
    fx = g[g.system == "tf_fix"].iloc[0]
    for i, r in g.iterrows():
        ref = chn if r.system in ("tokenflow", "sglang_chunked@official_node") else ch
        t13.loc[i, "eff_vs_chunked_%"] = pct(r.eff_tput, ref.eff_tput)
        t13.loc[i, "raw_vs_chunked_%"] = pct(r.raw_tput, ref.raw_tput)
        t13.loc[i, "ttft_vs_chunked_%"] = pct(r.mean_ttft_s, ref.mean_ttft_s)
        t13.loc[i, "p99_vs_chunked_%"] = pct(r.p99_ttft_s, ref.p99_ttft_s)
        t13.loc[i, "rebuffer_x_chunked"] = r.total_rebuffer_s / ref.total_rebuffer_s
        t13.loc[i, "eff_vs_fixI12_%"] = pct(r.eff_tput, fx.eff_tput)
        t13.loc[i, "ttft_vs_fixI12_%"] = pct(r.mean_ttft_s, fx.mean_ttft_s)
save(t13, "T13_table1_fixed", "Controlled workloads: SGLang-chunked, official TokenFlow, Fixed TokenFlow (pre-I12 and I12), "
     "+hysteresis, +Sync-Evict, +both; 3 reps. Official TokenFlow is compared with the chunked run of its own node",
     "reproduction/results/r3_table1/{p1b2,p1c,p1_official}_runs.csv; nodes wqd10naf05g7 (chunked, fix) / wqd10nba06g1 (official)")

# ------------------------------------------------------------------------------------------------------------------
# T14 Sync-Evict scheduler counters (raw fix traces) + T15 nsys GPU timelines
# ------------------------------------------------------------------------------------------------------------------
rows = []
for f in sorted(glob.glob(str(RAW / "*" / "_servers" / "*" / "tf_fix_trace.jsonl"))):
    last = None
    cfg = None
    for line in open(f):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("ev") == "counters":
            last = d
        elif d.get("ev") == "config":
            cfg = d
    if last is None:
        continue
    p = Path(f)
    pm = last.get("preempt_mem", 0)
    rows.append(dict(job=p.parents[2].name, server=p.parent.name, sync_evict=cfg["cfg"]["sync_evict"] if cfg else None,
                     hysteresis=cfg["cfg"]["hysteresis"] if cfg else None, mu=cfg.get("mu") if cfg else None,
                     preempt_mem=pm, mem_retry_ok=last.get("mem_retry_ok", 0),
                     mem_retry_no_token=last.get("mem_retry_NO_TOKEN", 0), mem_retry_other=last.get("mem_retry_OTHER", 0),
                     victims=last.get("preempt_victims", 0),
                     requeue_without_admission=last.get("requeue_without_admission", 0),
                     retry_admit_rate_pct=100 * last.get("mem_retry_ok", 0) / pm if pm else np.nan,
                     wasted_victim_pct=100 * last.get("requeue_without_admission", 0) / last.get("preempt_victims", 1)
                     if last.get("preempt_victims") else np.nan,
                     sync_evict_calls=last.get("sync_evict_calls", 0),
                     sync_wait_ms_per_call=(last.get("sync_evict_us", 0) / 1000 / last["sync_evict_calls"])
                     if last.get("sync_evict_calls") else np.nan,
                     sync_wait_total_s=last.get("sync_evict_us", 0) / 1e6))
if rows:
    cnt = pd.DataFrame(rows)
    save(cnt, "T14_fix_counters", "Fixed TokenFlow scheduler counters per server (cumulative over all runs of that server)",
         "data_raw_track_a/unpacked/<job>/_servers/<server>/tf_fix_trace.jsonl (last 'counters' event)")
else:
    print("[warn] raw traces not found; T14 kept from the previous build")

rows = []
for d in sorted(set(glob.glob(str(RAW / "r3_prof" / "*" / "prof_overlap.json")))):
    j = json.load(open(d))
    xk = j.get("transfer_kernels", {})
    if "33" not in xk:      # older profiles without host->device loads are taken from the repository copy below
        continue
    rows.append(dict(profile=Path(d).parent.name, window_s=j["window_s"], compute_busy_s=j["compute_busy_s"],
                     d2h_kernel_n=xk.get("29", {}).get("n"), d2h_kernel_busy_s=xk.get("29", {}).get("busy_s"),
                     d2h_overlap_compute=xk.get("29", {}).get("overlap_with_compute"),
                     h2d_kernel_n=xk.get("33", {}).get("n"), h2d_kernel_busy_s=xk.get("33", {}).get("busy_s"),
                     h2d_overlap_compute=xk.get("33", {}).get("overlap_with_compute"),
                     load_evict_overlap_ms=1000 * j.get("transfer_kernel_stream_pair_overlap_s", {}).get("29-33", 0.0)))
for d in sorted(glob.glob(str(RES / "r3_prof" / "*" / "prof2_overlap.json"))):
    j = json.load(open(d))
    xk = j.get("transfer_kernels", {})
    k = list(xk.keys())
    rows.append(dict(profile=Path(d).parent.name, window_s=j.get("window_s"), compute_busy_s=j.get("compute_busy_s"),
                     d2h_kernel_n=xk[k[0]]["n"] if k else None, d2h_kernel_busy_s=xk[k[0]]["busy_s"] if k else None,
                     d2h_overlap_compute=xk[k[0]]["overlap_with_compute"] if k else None))
if rows:
    save(pd.DataFrame(rows), "T15_nsys_overlap", "Nsight Systems physical GPU intervals: KV-copy kernels vs compute, "
         "and load (stream 33) vs evict (stream 29) overlap",
         "reproduction/results/r3_prof/*/prof2_overlap.json; data_raw_track_a/unpacked/r3_prof/*/prof_overlap.json")

# ------------------------------------------------------------------------------------------------------------------
# T16 BurstGPT 180 s window B on one node; T17 innovations calibration (from notes, raw summary not in Git)
# ------------------------------------------------------------------------------------------------------------------
wb = pd.read_csv(RES / "r3_winb_same" / "winb_runs.csv")
wbm = runs_mean(wb, cols=cols)
ref = wbm[wbm.system == "sglang_chunked"].iloc[0]
wbm["eff_vs_chunked_%"] = [pct(x, ref.eff_tput) for x in wbm.eff_tput]
wbm["ttft_vs_chunked_%"] = [pct(x, ref.mean_ttft_s) for x in wbm.mean_ttft_s]
wbm["p99_vs_chunked_%"] = [pct(x, ref.p99_ttft_s) for x in wbm.p99_ttft_s]
wbm["rebuffer_vs_chunked_%"] = [pct(x, ref.total_rebuffer_s) for x in wbm.total_rebuffer_s]
save(wbm, "T16_winB_same_node", "BurstGPT window B 180 s, chunked vs Fixed TokenFlow vs +Sync-Evict, same node, 3 reps",
     "reproduction/results/r3_winb_same/winb_runs.csv (job 1944400, node wqd10nba07g7, tree tffix_70176e29d)")

calib = pd.DataFrame([
    ("tf_fix (reference)", 14.0, 16.7, 22.9, 1.40, 3.20, 0.74, 0.06, 31.2, 15.2),
    ("hysteresis 0.5", 4.7, 6.7, 7.0, 1.41, 3.20, 1.00, 0.05, 30.4, 12.9),
    ("hysteresis 1.0", 4.7, 6.7, 7.0, 1.40, 3.19, 1.00, 0.05, 30.4, 13.0),
    ("cost-aware kappa=50/s", 4.3, 6.3, 7.0, 1.41, 3.19, 0.75, 0.05, 30.3, 12.9),
    ("cooldown 5 s", 12.0, 14.0, 19.1, 1.41, 3.20, 0.74, 0.05, 30.4, 15.3),
    ("minimum run 3 s", 13.3, 15.7, 21.8, 1.41, 3.19, 0.48, 0.06, 30.5, 15.3),
    ("combined (hyst+aging+cooldown+cost)", 11.0, 16.3, 17.1, 1.40, 3.19, 1.00, 0.05, 31.0, 3.9),
    ("sync-evict", 14.3, 17.0, 20.1, 0.49, 1.17, 0.98, 0.27, 32.5, 13.0)],
    columns=["variant", "preemptions_per_rep", "victims_per_rep", "h2d_ktokens_per_rep", "late_ttft_mean_s",
             "late_ttft_max_s", "early_stall_s", "late_stall_s", "makespan_s", "min_victim_buffer_at_resume_s"])
save(calib, "T17_innovation_calibration", "Innovation variants on the memtight Fig. 6 harness (calibration, 3 reps, "
     "job 1937429, node wqd10naf13g7, tree tffix_7112d0480, pre-I11)",
     "reproduction/notes/r3_results.md §6 (summary of raw r3_fig6_calib; values transcribed)")

# ------------------------------------------------------------------------------------------------------------------
# T18 QoS (Eq. 2): default weights and the stall-weight / TTFT-weight sweeps; best-share over the 48-point grid
# ------------------------------------------------------------------------------------------------------------------
qrows = []
for sub in ("table1_i12", "winb_same", "burst20fix"):
    p = RES / "r3_qos" / sub
    if not p.exists():
        continue
    gm = pd.read_csv(p / "qos_grid_mean.csv")
    gm["set"] = sub
    qrows.append(gm)
    bs = pd.read_csv(p / "qos_best_share.csv")
    save(bs, f"T18_qos_best_share_{sub}", f"Share of the 48 (tau, lambda, mu) grid points where each system has the best QoS ({sub})",
         f"reproduction/results/r3_qos/{sub}/qos_best_share.csv")
if qrows:
    q = pd.concat(qrows)
    save(q, "T18_qos_grid_all", "QoS (Eq. 2) grid means; tau as fraction of output length, lambda/mu in multiples of the reading rate",
         "reproduction/results/r3_qos/*/qos_grid_mean.csv (scripts/qos_eq12.py)")

(OUTDIR / "ALL_TABLES.md").write_text("# Track A tables (generated by scripts/build_tables.py)\n\n" + "\n".join(MD),
                                      encoding="utf-8", newline="\n")
print("done ->", OUTDIR)
