# Upstream version under reproduction

| Item | Value |
| --- | --- |
| Repository | https://github.com/SJTU-RTEAS/TokenFlow |
| Default branch | `tokenflow` (also has `main`, which is plain SGLang) |
| Upstream commit reproduced | `2f2ec646a0ab495df9262d961c5ad30743bf49b4` (2026-08-04, "docs: add EuroSys 2026 paper README and reproduction guide") |
| SGLang fork base | `505eb312e` (SGLang main, 2026-03-31) — per `kvoffload/technical_report.md` |
| TokenFlow-specific commits | `73a581d` … `15839d0` (2026-03-31 → 2026-04-24), `2030e43` (tech report), `9c961e0`/`e1e398b` (Docker, later reverted for Python files by `467d3be`) |
| Total commits in clone | 11106 |
| Local clone | `D:\2026fall\os\paper\TokenFlow` |
| Reproduction branch | `repro/os-course-2026fall` (local only, never pushed to upstream) |
| Cloned on | 2026-11-30 |

All reproduction material lives under `reproduction/`. Any change to upstream source files is made in a
separate, clearly labelled commit on the reproduction branch and listed in `reproduction/notes/code_changes.md`.

## What the public code is (important)

The public TokenFlow repository is **not** the exact system measured in the paper. It is a re-port of the
TokenFlow ideas ("kvoffload" branch by author s7a9) onto a 2026-03 SGLang. The paper says ~4000 lines of
Python and an Andes re-implementation; the public diff is ~1.2k lines in SGLang plus analysis tools, and
Andes is not included. See `paper_mapping.md` for the component-by-component mapping and the deviations.

Key upstream dependency pins (`python/pyproject.toml`): `torch==2.9.1`, `flashinfer_python==0.6.6`,
`sglang-kernel==0.4.0`, `transformers==5.3.0`, `cuda-python==12.9`, Python >= 3.10.
