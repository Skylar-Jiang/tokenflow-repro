"""Check the actual mapped HiCache writer and direct loader at Qwen KV dimensions."""
import json

import torch
from sgl_kernel.kvcacheio import transfer_kv_all_layer, transfer_kv_direct
from sglang.srt.mapped_host import allocate

N, LAYERS, WIDTH = 128, 24, 128


def main():
    torch.manual_seed(5721)
    host, offset = allocate((2, LAYERS, N, WIDTH), torch.float16)
    source = torch.randn((2, LAYERS, N, WIDTH), device="cuda", dtype=torch.float16)
    restored = torch.zeros_like(source)
    ids = torch.randperm(N)[:73]
    host_ids = torch.randperm(N)[:73]

    def ptrs(tensors, delta=0):
        return torch.tensor([x.data_ptr() + delta for x in tensors], device="cuda", dtype=torch.uint64)

    transfer_kv_all_layer(ptrs(source[0]), ptrs(host[0], offset), ptrs(source[1]),
                          ptrs(host[1], offset), ids.cuda(), host_ids.cuda(), 2*WIDTH, LAYERS,
                          block_quota=1, num_warps_per_block=8)
    torch.cuda.synchronize()
    assert torch.equal(source[:, :, ids, :].cpu(), host[:, :, host_ids, :])
    transfer_kv_direct([*host[0], *host[1]], [*restored[0], *restored[1]], host_ids, ids, 1)
    torch.cuda.synchronize()
    assert torch.equal(source[:, :, ids, :], restored[:, :, ids, :])
    print(json.dumps(dict(exact_match=True, layers=LAYERS, bytes_per_layer_token=2*WIDTH,
                          rows=len(ids), host_pointer_alias_delta=offset)))


if __name__ == "__main__":
    main()
