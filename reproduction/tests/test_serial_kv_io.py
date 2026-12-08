"""SGLANG_TF_FIX_SERIAL_KV_IO ("w/o load-evict overlap" ablation) in python/sglang/srt/managers/cache_controller.py.

The real start_writing / start_loading run against a fake device module that records which events each stream waits
on (CPU only). With the switch on, every load must wait for the last write and every write for the last load; with
the switch off there must be no cross-direction wait (the official behaviour).
Run: python -m pytest reproduction/tests/test_serial_kv_io.py -q
"""
import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[2] / "python/sglang/srt/managers/cache_controller.py"


class Rec:
    def __init__(self):
        self.current = "default"
        self.log = []  # (stream, "wait"/"record"/"kernel", tag)


class Event:
    n = 0

    def __init__(self, rec):
        Event.n += 1
        self.rec, self.tag, self.stream = rec, f"e{Event.n}", None

    def record(self, stream=None):
        self.stream = stream.name if stream is not None else self.rec.current
        self.rec.log.append((self.stream, "record", self.tag))

    def wait(self, stream):
        self.rec.log.append((stream.name, "wait", self.tag))


class Stream:
    def __init__(self, name):
        self.name = name


def make(serial):
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HiCacheController")
    funcs = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("start_writing", "start_loading")]
    mod = ast.fix_missing_locations(ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0), *funcs], type_ignores=[]))
    rec = Rec()

    @contextlib.contextmanager
    def stream_ctx(s):
        old, rec.current = rec.current, s.name
        try:
            yield
        finally:
            rec.current = old

    dm = SimpleNamespace(Event=lambda: Event(rec), stream=stream_ctx)
    op = SimpleNamespace(node_ids=[1])
    ns = dict(device_module=dm, _TF_SERIAL_KV_IO=serial,
              CacheOperation=SimpleNamespace(merge_ops=lambda q: op),
              HiCacheAck=lambda *a, **k: SimpleNamespace())
    exec(compile(mod, str(SRC), "exec"), ns)
    idx = SimpleNamespace(is_cuda=False)

    pe = SimpleNamespace(start_event=Event(rec), finish_event=Event(rec), complete=lambda i: None)
    host = SimpleNamespace(
        backup_from_device_all_layer=lambda *a: rec.log.append((rec.current, "kernel", "D2H")),
        load_to_device_per_layer=lambda *a: rec.log.append((rec.current, "kernel", "H2D")))
    c = SimpleNamespace(
        write_queue=[], load_queue=[], ack_write_queue=[], ack_load_queue=[], layer_num=2, io_backend="kernel",
        write_stream=Stream("write"), load_stream=Stream("load"), mem_pool_host=host, mem_pool_device=None,
        _tf_last_write_done=None, _tf_last_load_done=None,
        move_indices=lambda op: (idx, idx), _register_write_ack=lambda *a: None, _register_load_ack=lambda *a: None,
        layer_done_counter=SimpleNamespace(update_producer=lambda: 0, events=[pe]))
    write = lambda: (c.write_queue.append(1), ns["start_writing"](c))
    load = lambda: (c.load_queue.append(1), ns["start_loading"](c))
    return rec, c, write, load


def cross_waits(rec, c):
    """(stream, tag of the other-direction event it waited on)"""
    w = {t for s, k, t in rec.log if k == "record" and s == "write"}
    l = {t for s, k, t in rec.log if k == "record" and s == "load"}
    return [(s, t) for s, k, t in rec.log if k == "wait" and ((s == "load" and t in w) or (s == "write" and t in l))]


@pytest.mark.parametrize("serial", [False, True])
def test_cross_direction_fences(serial):
    rec, c, write, load = make(serial)
    write(); load(); write(); load()
    waits = cross_waits(rec, c)
    if not serial:
        assert waits == []                                 # official: loads and writes may overlap
    else:
        assert [s for s, _ in waits] == ["load", "write", "load"]  # every op after the first waits for the other
        kernels = [(s, t) for s, k, t in rec.log if k in ("kernel", "wait")]
        for i, (s, t) in enumerate(kernels):               # each fence precedes the kernel on its stream
            if (s, t) in waits:
                assert kernels[i + 1][0] == s and kernels[i + 1][1] in ("D2H", "H2D")


def test_load_fence_is_recorded_after_all_layers():
    rec, c, write, load = make(True)
    load()
    seq = [(s, k, t) for s, k, t in rec.log if s == "load"]
    assert seq[-1][1] == "record" and [k for _, k, _ in seq].count("kernel") == 2
