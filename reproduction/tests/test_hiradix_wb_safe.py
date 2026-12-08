"""I13 write-back safety (python/sglang/srt/mem_cache/hiradix_cache.py, SGLANG_TF_FIX_WB_SAFE), CPU only.

The real methods load_back / evict / evict_host / write_backup / _evict_backuped / _evict_regular /
_update_host_leaf_status are taken from the source file (ast) and run against a fake tree and a scripted cache
controller, so neither the sglang package nor a GPU is needed.
Run: python -m pytest reproduction/tests/test_hiradix_wb_safe.py -q
"""
import ast
import heapq
import itertools
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SRC = Path(__file__).resolve().parents[2] / "python/sglang/srt/mem_cache/hiradix_cache.py"
METHODS = ["write_backup", "evict", "_evict_backuped", "_evict_regular", "evict_host", "load_back",
           "_update_host_leaf_status"]
_ids = itertools.count(1)


class Node:
    def __init__(self, key, parent=None, value=None, host_value=None):
        self.id = next(_ids)
        self.key = list(key)
        self.parent = parent
        self.children = {}
        self.value = None if value is None else torch.tensor(value)
        self.host_value = None if host_value is None else torch.tensor(host_value)
        self.lock_ref = 0
        self.host_ref_counter = 0
        self.pin_expiry = 0
        self.pin_ttl = 0
        if parent is not None:
            parent.children[self.key[0]] = self

    evicted = property(lambda self: self.value is None)
    backuped = property(lambda self: self.host_value is not None)

    def protect_host(self):
        self.host_ref_counter += 1

    def release_host(self):
        if self.host_ref_counter > 0:
            self.host_ref_counter -= 1


class Controller:
    """write() / load() answer from scripted lists (None = no room); afterwards they succeed."""

    def __init__(self, write_script=(), load_script=(), policy="write_back"):
        self.write_policy = policy
        self.write_script, self.load_script = list(write_script), list(load_script)
        self.mem_pool_device_allocator = SimpleNamespace(free=lambda v: None)
        self.host_freed = []

    def write(self, device_indices, node_id):
        if self.write_script and self.write_script.pop(0) is None:
            return None
        return torch.arange(len(device_indices)) + 1000

    def load(self, host_indices, node_id):
        if self.load_script and self.load_script.pop(0) is None:
            return None
        return torch.arange(len(host_indices)) + 2000

    def evict_device(self, v):
        return len(v)

    def evict_host(self, v):
        self.host_freed.append(v)
        return len(v)


def make_cache(wb_safe, ctrl):
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HiRadixCache")
    funcs = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert {f.name for f in funcs} == set(METHODS)
    mod = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0), *funcs],
                     type_ignores=[])
    ns = dict(torch=torch, time=time, heapq=heapq, logger=logging.getLogger("t"), _TF_FIX_WB_SAFE=wb_safe,
              _repro_trace=SimpleNamespace(ENABLED=False), EvictParams=lambda num_tokens: SimpleNamespace(
                  num_tokens=num_tokens), EvictResult=lambda num_tokens_evicted: num_tokens_evicted)
    exec(compile(ast.fix_missing_locations(mod), str(SRC), "exec"), ns)

    class Cache:
        pass

    for name in METHODS:
        setattr(Cache, name, ns[name])
    c = Cache()
    c.cache_controller = ctrl
    c.root_node = Node([0], value=[0])
    c.root_node.lock_ref = 1  # as in RadixCache.reset(): the root is never evicted
    c.evictable_leaves, c.evictable_host_leaves = set(), set()
    c.ongoing_write_through, c.ongoing_load_back = {}, {}
    c.evictable_size_, c.load_back_threshold, c.metrics_collector, c.enable_storage = 0, 0, None, False
    c.get_child_key_fn = lambda key: key[0]
    c.eviction_strategy = SimpleNamespace(get_priority=lambda n: n.id)
    c._is_pinned = lambda n: False
    c._clear_pin = lambda n: None
    c._record_remove_event = lambda n: None
    c.update_eviction_metrics = lambda *a: None
    c.inc_lock_ref = lambda n: SimpleNamespace(delta=0)
    c.dec_lock_ref = lambda n: None
    c._update_leaf_status = lambda n: None

    def writing_check(write_back=False):  # write-back: all pending copies complete
        c.ongoing_write_through.clear()

    def delete_leaf(node):  # radix_cache._delete_leaf
        v = node.parent.children.pop(c.get_child_key_fn(node.key), None)
        assert v == node, "parent does not have child key"
        c.evictable_leaves.discard(node)

    c.writing_check, c._delete_leaf = writing_check, delete_leaf
    return c


def scenario(wb_safe):
    """root -> L (host only, a waiting request's prefix) and root -> D (device, never written back).
    load_back(L): GPU full -> evict() -> D written back -> host full -> evict_host()."""
    ctrl = Controller(write_script=[None], load_script=[None])
    c = make_cache(wb_safe, ctrl)
    L = Node([5, 6, 7], parent=c.root_node, host_value=[10, 11, 12])
    D = Node([8, 9], parent=c.root_node, value=[20, 21])
    c.evictable_host_leaves.add(L)
    c.evictable_leaves.add(D)
    loaded = c.load_back(L)
    return c, L, D, loaded


def test_official_write_back_frees_the_host_nodes_being_loaded():
    c, L, D, loaded = scenario(wb_safe=False)
    assert loaded is not None
    assert c.root_node.children.get(5) is not L          # L left the tree although it is now on the GPU
    assert L.value is not None and L.parent is c.root_node  # ... and still points at its old parent
    # later: L is evicted from the GPU again, becomes a host leaf, and host eviction trips over it
    c._evict_backuped(L)
    assert L in c.evictable_host_leaves
    with pytest.raises(AssertionError, match="parent does not have child key"):
        c.evict_host(10)


def test_wb_safe_keeps_the_host_nodes_being_loaded():
    c, L, D, loaded = scenario(wb_safe=True)
    assert loaded is not None and c.root_node.children[5] is L
    assert L.host_ref_counter == 0                       # protection released after load_back
    assert D.backuped and D.evicted                       # the device victim was written back and evicted
    c._evict_backuped(L)
    c.evict_host(10)                                      # no assertion: L is a proper host leaf
    assert 5 not in c.root_node.children


def test_official_write_back_with_full_host_asserts():
    ctrl = Controller(write_script=[None, None])         # no host room, nothing evictable on the host
    c = make_cache(False, ctrl)
    D = Node([8, 9], parent=c.root_node, value=[20, 21])
    c.evictable_leaves.add(D)
    with pytest.raises(AssertionError):
        c.evict(SimpleNamespace(num_tokens=2))


def test_wb_safe_drops_node_when_host_is_full():
    ctrl = Controller(write_script=[None, None])
    c = make_cache(True, ctrl)
    D = Node([8, 9], parent=c.root_node, value=[20, 21])
    c.evictable_leaves.add(D)
    assert c.evict(SimpleNamespace(num_tokens=2)) == 2
    assert 8 not in c.root_node.children                  # dropped like write-through would


def test_wb_safe_does_not_change_write_through():
    for safe in (False, True):
        ctrl = Controller(policy="write_through")
        c = make_cache(safe, ctrl)
        L = Node([5], parent=c.root_node, host_value=[10])
        D = Node([8, 9], parent=c.root_node, value=[20, 21], host_value=[30, 31])
        c.evictable_host_leaves.add(L)
        c.evictable_leaves.add(D)
        assert c.evict(SimpleNamespace(num_tokens=2)) == 2
        assert D.evicted and c.root_node.children[5] is L and ctrl.host_freed == []


def stale_leaf(wb_safe):
    """A node that left the tree but is still listed in evictable_host_leaves (the state behind both crashes)."""
    ctrl = Controller()
    c = make_cache(wb_safe, ctrl)
    c.logger_msgs = []
    X = Node([7, 8], parent=c.root_node, host_value=[40, 41])
    del c.root_node.children[7]                            # detached by some other path, host slots already freed
    Y = Node([9], parent=c.root_node, host_value=[50])    # a proper host leaf
    c.evictable_host_leaves.update({X, Y})
    return c, ctrl, X, Y


def test_official_evict_host_asserts_on_stale_leaf():
    c, ctrl, X, Y = stale_leaf(False)
    with pytest.raises(AssertionError, match="parent does not have child key"):
        c.evict_host(10)


def test_wb_safe_evict_host_skips_stale_leaf_without_freeing_it():
    c, ctrl, X, Y = stale_leaf(True)
    c.evict_host(10)
    freed = [v.tolist() for v in ctrl.host_freed]
    assert [40, 41] not in freed                          # no double free of the stale node's host slots
    assert [50] in freed and 9 not in c.root_node.children  # the proper leaf is still evicted
    assert X not in c.evictable_host_leaves and c.tf_stale_host_leaves == 1
