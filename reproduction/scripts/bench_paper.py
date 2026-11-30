"""Thin wrapper around `python -m sglang.bench_serving` for the reproduction.

It does NOT modify upstream code. It only optionally replaces the length sampler of the
`random` dataset so that lengths follow the paper's description (§7.3: "Input/output lengths
follow normal distributions" with the stated *mean* lengths).

Length modes (env TF_LEN_DIST):
  * "official" (default upstream behaviour): uniform integer in [range_ratio*L, L]  -> mean 0.6*L for 0.2
  * "paper_normal": N(L, (TF_LEN_STD_FRAC*L)^2) clipped to [(1-TF_LEN_CLIP)*L, (1+TF_LEN_CLIP)*L]
       defaults TF_LEN_STD_FRAC=0.1, TF_LEN_CLIP=0.2 ("0.2 range ratio" read as a ±20 % band).
       The std is NOT given in the paper; this is our documented assumption.

Everything else (ShareGPT-token prompt construction, seed handling, Poisson arrivals via
np.random.exponential, output_speed injection, JSONL outputs) is the official bench_serving.
The sampler draws from the global np.random state seeded by bench_serving's --seed, so the
request sequence is identical for every system under test.
"""
import os
import sys

import numpy as np


def _paper_normal_lens(full_len: int, range_ratio: float, num: int):
    if full_len <= 0:
        return [0] * num
    std_frac = float(os.environ.get("TF_LEN_STD_FRAC", "0.1"))
    clip = float(os.environ.get("TF_LEN_CLIP", "0.2"))
    lo = max(int(round(full_len * (1 - clip))), 1)
    hi = int(round(full_len * (1 + clip)))
    x = np.random.normal(loc=full_len, scale=std_frac * full_len, size=num)
    return np.clip(np.rint(x), lo, hi).astype(int).tolist()


def main():
    mode = os.environ.get("TF_LEN_DIST", "official")
    if mode == "paper_normal":
        import sglang.benchmark.datasets.common as common
        import sglang.benchmark.datasets.random as rnd

        common.compute_random_lens = _paper_normal_lens
        rnd.compute_random_lens = _paper_normal_lens
        print(f"[bench_paper] length sampler = paper_normal "
              f"(std_frac={os.environ.get('TF_LEN_STD_FRAC', '0.1')}, clip={os.environ.get('TF_LEN_CLIP', '0.2')})",
              flush=True)
    elif mode != "official":
        raise SystemExit(f"unknown TF_LEN_DIST={mode}")
    else:
        print("[bench_paper] length sampler = official uniform", flush=True)

    import runpy

    sys.argv = ["sglang.bench_serving"] + sys.argv[1:]
    runpy.run_module("sglang.bench_serving", run_name="__main__")


if __name__ == "__main__":
    main()
