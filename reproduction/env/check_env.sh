#!/usr/bin/env bash
# Stage-1 environment checks. Usage: CUDA_VISIBLE_DEVICES=0 bash check_env.sh
set -uo pipefail
PY="${PY:-$HOME/miniconda3/envs/tokenflow/bin/python}"
echo "== date: $(date -Is)  host: $(hostname)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.max --format=csv
echo "== versions"
"$PY" - <<'EOF'
import sys, importlib, torch
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
for m in ["sglang", "flashinfer", "sgl_kernel", "transformers", "xgrammar", "triton", "flash_attn"]:
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, "__version__", "?"), getattr(mod, "__file__", "?"))
    except Exception as e:
        print(m, "IMPORT FAIL", repr(e)[:200])
import sglang
print("sglang imported from:", sglang.__file__)
EOF
echo "== CUDA minimal test (GPU visible as cuda:0)"
"$PY" - <<'EOF'
import time, torch
assert torch.cuda.is_available()
p = torch.cuda.get_device_properties(0)
print("device", p.name, f"{p.total_memory/2**30:.1f} GiB", "sm_%d%d" % (p.major, p.minor))
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize(); t = time.time()
for _ in range(50): b = a @ a
torch.cuda.synchronize(); dt = time.time() - t
print(f"bf16 matmul: {50*2*4096**3/dt/1e12:.1f} TFLOPS")
# pinned host <-> device bandwidth (PCIe), relevant for KV offload
n = 1 << 30
h = torch.empty(n, dtype=torch.uint8, pin_memory=True); d = torch.empty(n, dtype=torch.uint8, device="cuda")
for name, f in [("H2D", lambda: d.copy_(h, non_blocking=True)), ("D2H", lambda: h.copy_(d, non_blocking=True))]:
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(5): f()
    torch.cuda.synchronize(); print(f"{name} pinned: {5*n/(time.time()-t)/1e9:.1f} GB/s")
x = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64, pin_memory=True)
print("pinned small tensor ->cuda ok:", x.to("cuda", non_blocking=True).sum().item())
EOF
echo "== flashinfer / sgl_kernel smoke"
"$PY" - <<'EOF'
import torch
try:
    import sgl_kernel
    x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16); w = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
    y = sgl_kernel.rmsnorm(x, w); torch.cuda.synchronize(); print("sgl_kernel.rmsnorm ok", tuple(y.shape))
except Exception as e: print("sgl_kernel FAIL", repr(e)[:300])
try:
    import flashinfer
    q = torch.randn(4, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(4, 1024, 8, 128, device="cuda", dtype=torch.bfloat16)
    o = flashinfer.single_decode_with_kv_cache(q[0], k[0], k[0], kv_layout="NHD"); torch.cuda.synchronize()
    print("flashinfer single_decode ok", tuple(o.shape))
except Exception as e: print("flashinfer FAIL", repr(e)[:300])
EOF
echo "== limits"; ulimit -l; free -g | head -2; df -h "$HOME" | tail -1
echo "== server args (kv offload / hicache)"
"$PY" -m sglang.launch_server --help 2>/dev/null | grep -A2 -E "kv-offload|enable-hierarchical-cache|hicache-size|hicache-write-policy|chunked-prefill-size|priority-scheduling-preemption" | head -80
