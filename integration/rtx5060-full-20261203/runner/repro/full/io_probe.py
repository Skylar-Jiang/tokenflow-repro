"""Exercise the installed direct KV transfer primitive in both directions."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys

SHAPE = (8192, 512)
LAYERS = 4


def run_child(serial):
    import torch
    from sgl_kernel.kvcacheio import transfer_kv_direct
    from sglang.srt.full_repro import TransferTrace

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    load = torch.cuda.Stream()
    write = torch.cuda.Stream()
    trace = TransferTrace(torch.cuda)
    indices = torch.arange(SHAPE[0], dtype=torch.int64)
    host_load = [torch.empty(SHAPE, dtype=torch.float16, pin_memory=True).fill_(k + 1)
                 for k in range(LAYERS)]
    host_write = [torch.empty(SHAPE, dtype=torch.float16, pin_memory=True) for _ in host_load]
    gpu_write = [torch.full(SHAPE, 17 + k, dtype=torch.float16, device="cuda")
                 for k in range(LAYERS)]
    gpu_load = [torch.empty_like(t) for t in gpu_write]
    bytes_per_token = SHAPE[1] * LAYERS * host_load[0].element_size()

    def copy(direction, stream, source, target):
        with torch.cuda.stream(stream):
            ready.wait(stream)
            begin = trace.start(stream)
            transfer_kv_direct(source, target, indices, indices, 1)
            trace.end(direction, stream, begin, SHAPE[0], bytes_per_token, None)

    torch.cuda.synchronize()
    for _ in range(6):
        # A shared gate lets the host enqueue both directions before the measured copies begin.
        ready = torch.cuda.Event()
        torch.cuda._sleep(25_000_000)
        ready.record()
        copy("d2h", write, gpu_write, host_write)
        copy("h2d", load, host_load, gpu_load)
        torch.cuda.synchronize()
        trace.flush()
    assert all(torch.equal(a, b.cpu()) for a, b in zip(host_load, gpu_load, strict=True))
    assert all(torch.equal(a, b.cpu()) for a, b in zip(host_write, gpu_write, strict=True))
    print(json.dumps({"serial": serial, "device": torch.cuda.get_device_name(0),
                      "bytes_each_direction": SHAPE[0] * bytes_per_token, "verified": True}))


def device_properties():
    lib=ctypes.CDLL("libcuda.so.1")
    device, count=ctypes.c_int(), ctypes.c_int()
    initialized=lib.cuInit(0)
    selected=lib.cuDeviceGet(ctypes.byref(device), 0) if initialized==0 else None
    # CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT from cuda.h.
    status=lib.cuDeviceGetAttribute(ctypes.byref(count), 40, device) if selected==0 else None
    return dict(cuda_init=initialized,device_rc=selected,async_engine_count_rc=status,
                async_engine_count=count.value if status==0 else None)


def run_parent(session):
    output = session / "analysis" / "io-probe"
    output.mkdir(parents=True, exist_ok=True)
    (output / "device-properties.json").write_text(json.dumps(device_properties(), indent=2) + "\n")
    cases = {}
    for mode in ("parallel", "serial"):
        prefix = output / mode
        env = dict(os.environ, SGLANG_REPRO_TRACE_FILE=str(prefix),
                   SGLANG_REPRO_SERIAL_KV_IO=str(int(mode == "serial")),
                   PYTHONPATH=str(session / "paper-ablation-source" / "python"))
        with (output / f"{mode}.log").open("w") as log:
            with subprocess.Popen([sys.executable, __file__, "--child", mode], env=env,
                                  stdout=log, stderr=subprocess.STDOUT) as child:
                try:
                    code = child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
                    raise
                if code:
                    raise RuntimeError(f"CUDA {mode} case failed, see {log.name}")
        event_path = output / f"{mode}.{child.pid}"
        events = [json.loads(line) for line in event_path.read_text().splitlines()]
        assert len(events) == 12 and all(e["ev"] == "kv_transfer" for e in events)
        assert all(e["serialized"] == (mode == "serial") for e in events)
        ordered = sorted(events, key=lambda e: e["gpu_begin_ms"])
        writes = [e for e in ordered if e["direction"] == "d2h"]
        loads = [e for e in ordered if e["direction"] == "h2d"]
        assert len(writes) == len(loads) == 6
        overlaps = [max(0, min(write["gpu_end_ms"], load["gpu_end_ms"]) -
                        max(write["gpu_begin_ms"], load["gpu_begin_ms"]))
                    for write, load in zip(writes, loads, strict=True)]
        cases[mode] = {"overlap_ms": overlaps}
    gate = {"minimum_observed_overlap_ms": 0.03, "cases": cases,
            "overlap_disabled": max(cases["parallel"]["overlap_ms"][1:]) > .03
            and max(cases["serial"]["overlap_ms"][1:]) < .03}
    (output / "outcome.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", nargs="?", type=Path)
    parser.add_argument("--child", choices=["parallel", "serial"])
    args = parser.parse_args()
    if args.child:
        run_child(args.child == "serial")
    else:
        run_parent(args.session.resolve())
