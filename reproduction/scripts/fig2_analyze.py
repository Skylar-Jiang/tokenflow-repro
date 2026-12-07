"""Fig. 2 micro-benchmark on Llama-3-8B / RTX 4090: SGLang under bursts of N simultaneous requests (512 in / 1024 out).

Paper Fig. 2 (H200): left TTFT mean / P99 vs burst load with a 1.3 s target line; right per-request generation speed vs
"2x average reading speed". Here the x-axis is the burst size N (10 ... 120); the reading speed is 20 tok/s, so the
reference line is 40 tok/s. Per run (analyze_runs.analyze_run) and per burst size (mean over reps):
  * TTFT mean / P99 and the share of requests above 1.3 s (head-of-line blocking);
  * per-request generation speed (tokens after the first / decode time) mean and P10, and the share above 2x reading;
  * token over-generation: mean / max client buffer (generated - consumed tokens) when each token is produced, and the
    share of generated tokens that are still unread when the request finishes;
  * peak KV usage from the server log ("token usage" of decode batches, persistent server shared by the reps).
Usage: python fig2_analyze.py RAW_RUNS_DIR OUT_DIR
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_runs import analyze_run, consume_times, read_requests, token_times  # noqa: E402

READ = 20.0
TTFT_TARGET = 1.3


def unread_at_finish(run_dir, rate=READ):
    """Share of generated tokens not yet consumed when generation of the request ends."""
    tot = unread = 0
    for r in read_requests(run_dir):
        g = token_times(r)
        if len(g) == 0:
            continue
        c = consume_times(g, float(r.get("output_speed") or rate))
        unread += int(np.sum(c > g[-1]))
        tot += len(g)
    return unread / max(tot, 1)


def kv_peak(server_dir):
    p = server_dir / "server.log.gz"
    op = gzip.open if p.exists() else open
    p = p if p.exists() else server_dir / "server.log"
    if not p.exists():
        return None
    with op(p, "rt", errors="ignore") as f:
        u = [float(m.group(1)) for m in re.finditer(r"token usage: ([0-9.]+)", f.read())]
    return max(u) if u else None


def main():
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows, reqs = [], []
    for d in sorted(raw.glob("burst*__*__r*")):
        if not (d / "DONE").exists():      # finished runs only (a running job's directory may be pulled)
            continue
        r, df = analyze_run(d)
        ok = df[df.success]
        n = int(re.match(r"burst(\d+)", r["workload"]).group(1))
        rows.append(dict(system=r["system"], burst=n, rep=r["rep"], host=r.get("gpu_host"), n_ok=len(ok),
                         ttft_mean=ok.ttft_s.mean(), ttft_p99=np.percentile(ok.ttft_s, 99),
                         ttft_over_target=(ok.ttft_s > TTFT_TARGET).mean(),
                         speed_mean=ok.gen_rate_tps.mean(), speed_p10=np.percentile(ok.gen_rate_tps, 10),
                         speed_over_2x=(ok.gen_rate_tps > 2 * READ).mean(),
                         buffer_max_mean=ok.max_buffer.mean(), rebuffer_s_mean=ok.rebuffer_s.mean(),
                         unread_at_finish=unread_at_finish(d), raw_tput=r["raw_tput"], eff_tput=r["eff_tput"]))
        reqs.append(df.assign(system=r["system"], burst=n, rep=r["rep"]))
    runs = pd.DataFrame(rows)
    # KV peak per persistent server (all reps share it)
    srv = raw / "_servers"
    kv = {}
    if srv.exists():
        for s in srv.iterdir():
            kv[s.name] = kv_peak(s)
    runs.to_csv(out / "fig2_runs.csv", index=False)
    pd.concat(reqs).to_csv(out / "fig2_requests.csv", index=False)
    g = runs.groupby(["system", "burst"]).mean(numeric_only=True).drop(columns=["rep"]).reset_index()
    g["reps"] = runs.groupby(["system", "burst"]).size().values
    g.to_csv(out / "fig2_summary.csv", index=False)
    pd.Series(kv, name="kv_usage_peak").to_csv(out / "fig2_server_kv_peak.csv")
    with open(out / "fig2_summary.md", "w") as f:
        f.write(g.to_markdown(index=False, floatfmt=".3g"))
    print(g.to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for s, gs in g.groupby("system"):
            ax[0].plot(gs.burst, gs.ttft_mean, "o-", label=f"{s} mean")
            ax[0].plot(gs.burst, gs.ttft_p99, "s--", label=f"{s} P99")
            ax[1].plot(gs.burst, gs.speed_mean, "o-", label=f"{s} mean")
            ax[1].plot(gs.burst, gs.speed_p10, "s--", label=f"{s} P10")
        ax[0].axhline(TTFT_TARGET, color="red", lw=1)
        ax[1].axhline(2 * READ, color="red", lw=1)
        ax[0].set(xlabel="burst size (requests)", ylabel="TTFT (s)")
        ax[1].set(xlabel="burst size (requests)", ylabel="generation speed (tok/s)")
        for a in ax:
            a.legend(fontsize=7)
        fig.suptitle("Fig. 2 on RTX 4090 24 GB, Llama-3-8B, 512/1024 tokens (red: 1.3 s, 2x reading speed)")
        fig.tight_layout()
        fig.savefig(out / "fig2_4090.png", dpi=130)
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
