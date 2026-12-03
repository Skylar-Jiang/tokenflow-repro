"""Explicitly map the pinned host KV allocation in the WSL CUDA address space."""
import ctypes as c
import math
import os
import weakref

import torch

ENABLED = os.environ.get("SGLANG_REPRO_MAPPED_WRITE") == "1"


def _check(code, name):
    if code:
        raise RuntimeError(f"{name} failed with CUDA status {code}")


def allocate(shape, dtype):
    cuda = c.CDLL("libcudart.so.12")
    cuda.cudaHostAlloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t, c.c_uint]
    cuda.cudaHostGetDevicePointer.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_uint]
    cuda.cudaFreeHost.argtypes = [c.c_void_p]
    host, device = c.c_void_p(), c.c_void_p()
    nbytes = math.prod(shape) * dtype.itemsize
    _check(cuda.cudaHostAlloc(c.byref(host), nbytes, 2), "cudaHostAllocMapped")
    try:
        _check(cuda.cudaHostGetDevicePointer(c.byref(device), host, 0), "cudaHostGetDevicePointer")
        owner = (c.c_ubyte * nbytes).from_address(host.value)
        weakref.finalize(owner, cuda.cudaFreeHost, host)
        tensor = torch.frombuffer(owner, dtype=dtype).view(shape)
    except Exception:
        if "owner" not in locals():
            cuda.cudaFreeHost(host)
        raise
    return tensor, device.value - host.value
