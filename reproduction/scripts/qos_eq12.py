"""Paper QoS metric (TokenFlow §3.2, Eq. 1-2) with a transparent sensitivity analysis.

QoS = 1/T * sum_i ( sum_j w_ij - lambda * ttft_i - mu * Rebuffer_i )                     (Eq. 2)
w_ij = 1 if B_ij <= tau_i else max(1 - alpha_i * (B_ij - tau_i), 0)                     (Eq. 1)

The paper leaves tau, alpha, lambda and mu unspecified ("tau ... related to the total output length", "alpha > 0 is a
tunable decay factor", "lambda and mu reflecting the importance of ..."). We therefore:
  * tie tau and alpha to the §7.1.3 effective-throughput thresholds: tau_i = t1 * L_i, alpha_i = 1 / ((t2 - t1) * L_i),
    so lambda = mu = 0 reproduces effective throughput exactly (checked against analyze_runs.py: eff_tput);
  * express lambda and mu in tokens per second of delay, in multiples of the reading rate r (lambda = r: one second of
    TTFT costs the tokens the user would have read in that second);
  * report every grid point and how often each system ranks first, instead of picking one setting.
Consumption model, B_ij, Rebuffer_i and T are exactly those of analyze_runs.py (user starts reading at the first token,
one token per 1/r s, pausing when the buffer is empty; T = first send to last token).

Usage: python qos_eq12.py OUT_DIR RUNS_DIR[::REGEX] [RUNS_DIR[::REGEX] ...] [--match REGEX]
A per-directory ::REGEX keeps only matching run directories of that RUNS_DIR (e.g. one system from a mixed job).
Only finished runs (DONE marker) are used; crashed runs are reported on stderr.
"""
import argparse
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_runs import consume_times, read_requests, token_times, token_weights  # noqa: E402

TAUS = [(0.05, 0.10), (0.10, 0.20), (0.20, 0.40)]
LAMBDA_X = [0.0, 0.5, 1.0, 5.0]          # x reading rate r
MU_X = [0.0, 1.0, 5.0, 20.0]
DEFAULT = ((0.10, 0.20), 1.0, 1.0)


def run_terms(run_dir: Path):
    """Per-run sums needed for every grid point: sum_w per tau pair, sum r_i*ttft_i, sum r_i*rebuffer_i, T."""
    import json
    meta = json.loads((run_dir / "meta.json").read_text())
    reqs = read_requests(run_dir)
    rate = float(meta.get("output_speed") or 20)
    start = min(r["start_time"] - (r.get("send_time") or 0.0) for r in reqs)
    end = start
    sw = {t: 0.0 for t in TAUS}
    s_ttft = s_reb = 0.0
    n_ok = 0
    for r in reqs:
        g = token_times(r)
        if len(g) == 0:
            continue
        n_ok += 1
        r_i = float(r.get("output_speed") or rate)
        c = consume_times(g, r_i)
        for t in TAUS:
            sw[t] += token_weights(g, c, len(g), *t)[0].sum()
        stalls = np.maximum(g[1:] - (c[:-1] + 1.0 / r_i), 0.0) if len(g) > 1 else np.array([0.0])
        s_ttft += r_i * r["ttft"]            # lambda, mu are multiples of r_i -> fold r_i in here
        s_reb += r_i * stalls.sum()
        end = max(end, g[-1])
    return dict(run_id=meta["run_id"], workload=meta["workload"], system=meta["system"],
                tag=meta.get("extra_tag") or "", rep=meta["rep"], host=meta.get("gpu_host"),
                src_commit=meta.get("src_commit"), n=len(reqs), n_ok=n_ok, T=end - start,
                s_ttft=s_ttft, s_reb=s_reb, **{f"sw_{a}_{b}": v for (a, b), v in sw.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--match", default=".*")
    a = ap.parse_args()
    rows = []
    for spec in a.runs:
        rd, _, sub = spec.partition("::")
        for m in sorted(Path(rd).glob("*/meta.json")):
            if not (m.parent / "DONE").exists():
                print(f"not finished, left out: {m.parent}", file=sys.stderr)
                continue
            if re.search(a.match, m.parent.name) and re.search(sub or ".*", m.parent.name):
                try:
                    rows.append(run_terms(m.parent))
                except Exception as e:  # noqa: BLE001 - report and keep going
                    print(f"skip {m.parent}: {e}", file=sys.stderr)
    terms = pd.DataFrame(rows)
    terms["label"] = terms.system + terms.tag.map(lambda t: f"[{t}]" if t else "")
    grid = []
    for (t1, t2), lx, mx in itertools.product(TAUS, LAMBDA_X, MU_X):
        q = (terms[f"sw_{t1}_{t2}"] - lx * terms.s_ttft - mx * terms.s_reb) / terms["T"]
        grid.append(terms[["run_id", "workload", "label", "rep"]].assign(tau1=t1, tau2=t2, lam_x=lx, mu_x=mx, qos=q))
    g = pd.concat(grid)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    terms.to_csv(out / "qos_terms.csv", index=False)
    g.to_csv(out / "qos_grid_runs.csv", index=False)
    keys = ["workload", "tau1", "tau2", "lam_x", "mu_x"]
    mean = g.groupby(keys + ["label"]).qos.agg(["mean", "std", "count"]).reset_index()
    mean.to_csv(out / "qos_grid_mean.csv", index=False)
    # ranking stability: share of grid points where each system has the highest mean QoS
    best = mean.loc[mean.groupby(keys)["mean"].idxmax()]
    share = best.groupby(["workload", "label"]).size().unstack(fill_value=0)
    share = share.div(share.sum(axis=1), axis=0).round(3)
    share.to_csv(out / "qos_best_share.csv")
    (t1, t2), lx, mx = DEFAULT
    d = mean[(mean.tau1 == t1) & (mean.tau2 == t2) & (mean.lam_x == lx) & (mean.mu_x == mx)]
    d.pivot(index="label", columns="workload", values="mean").round(1).to_csv(out / "qos_default.csv")
    print("default (tau=0.1/0.2 L, lambda = mu = r):")
    print(d.pivot(index="label", columns="workload", values="mean").round(1).to_string())
    print("\nshare of the 48 grid points where the system has the best mean QoS:")
    print(share.to_string())


if __name__ == "__main__":
    main()
