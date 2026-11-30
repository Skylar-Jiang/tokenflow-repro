"""Compute SGLang's own default memory settings for a 24 GB RTX 4090 (the paper's card) and the
resulting KV-pool size for a given model, so that runs on the 48 GB card can use the same KV budget.

SGLang (this fork) sets, for 20 GB <= gpu_mem < 35 GB: chunked_prefill_size=2048, cuda_graph_max_bs=24,
mem_fraction_static = (gpu_mem - reserved_mem) / gpu_mem   (server_args._handle_gpu_memory_settings)
and the KV pool = post_load_free - pre_load_free * (1 - mem_fraction_static)  (profile_max_num_token).
"""
import json
import sys

from sglang.srt.server_args import ServerArgs

GPU_MEM_MIB_4090 = 24564  # nvidia-smi memory.total of a 24 GB RTX 4090
model_path = sys.argv[1]
weights_gib = float(sys.argv[2])            # measured weight footprint (GiB) from the server log
ctx_overhead_gib = float(sys.argv[3]) if len(sys.argv) > 3 else 0.55  # CUDA context + misc before load

sa = ServerArgs.__new__(ServerArgs)
# minimal init: use dataclass defaults, then only run the memory heuristic
for f in ServerArgs.__dataclass_fields__.values():
    if f.default is not f.default_factory:  # type: ignore
        try:
            setattr(sa, f.name, f.default if not callable(f.default_factory) else f.default_factory())
        except Exception:
            setattr(sa, f.name, f.default)
sa.model_path = model_path
sa.tp_size = sa.pp_size = 1
sa.device = "cuda"
sa._handle_gpu_memory_settings(GPU_MEM_MIB_4090)
f = sa.mem_fraction_static
total_gib = GPU_MEM_MIB_4090 / 1024
pre_free = total_gib - ctx_overhead_gib
post_free = pre_free - weights_gib
rest = post_free - pre_free * (1 - f)
cfg = json.load(open(f"{model_path}/config.json"))
kv_heads = cfg.get("num_key_value_heads", cfg["num_attention_heads"])
head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
cell = cfg["num_hidden_layers"] * kv_heads * head_dim * 2 * 2  # K+V, bf16
tokens = int(rest * (1 << 30)) // cell
print(json.dumps(dict(gpu_mem_mib=GPU_MEM_MIB_4090, chunked_prefill_size=sa.chunked_prefill_size,
                      cuda_graph_max_bs=sa.cuda_graph_max_bs, mem_fraction_static=f,
                      weights_gib=weights_gib, ctx_overhead_gib=ctx_overhead_gib,
                      kv_bytes_per_token=cell, kv_pool_gib=round(rest, 3), max_total_tokens=tokens), indent=1))
