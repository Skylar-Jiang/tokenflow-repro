"""Build an isolated SGLang snapshot with mapped SM stores and direct DMA loads."""
import difflib
from pathlib import Path
import shutil
import sys


def patch(file, replacements, class_name=None):
    old = file.read_text()
    start, end = 0, len(old)
    if class_name:
        start = old.index("class " + class_name)
        end = old.index("\nclass ", start + 1)
    new = old[start:end]
    for before, after in replacements:
        if new.count(before) != 1:
            raise RuntimeError(f"Unexpected source around {before!r} in {file}")
        new = new.replace(before, after)
    new = old[:start] + new + old[end:]
    file.write_text(new)
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        fromfile=str(file.name) + ".before", tofile=file.name))


def main(session):
    target = session / "paper-hybrid-source"
    shutil.copytree(session / "paper-ablation-source", target, ignore=shutil.ignore_patterns("__pycache__"))
    srt = target / "python/sglang/srt"
    shutil.copy2(Path(__file__).with_name("mapped_host.py"), srt / "mapped_host.py")
    result = patch(srt / "mem_cache/memory_pool_host.py", [
        ("class MHATokenToKVPoolHost(HostKVCache):",
         "from sglang.srt import mapped_host as _mapped_host\n\n\nclass MHATokenToKVPoolHost(HostKVCache):"),
        ("        self.k_data_ptrs = torch.tensor(\n            [x.data_ptr() for x in self.k_data_refs],",
         "        self.k_data_ptrs = torch.tensor(\n            [x.data_ptr() + getattr(self, \"_mapped_offset\", 0) for x in self.k_data_refs],"),
        ("        self.v_data_ptrs = torch.tensor(\n            [x.data_ptr() for x in self.v_data_refs],",
         "        self.v_data_ptrs = torch.tensor(\n            [x.data_ptr() + getattr(self, \"_mapped_offset\", 0) for x in self.v_data_refs],"),
        ('''        self.layout_dim = self.token_stride_size * self.layer_num

        alloc_func''', '''        self.layout_dim = self.token_stride_size * self.layer_num

        if _mapped_host.ENABLED:
            if not self.pin_memory or self.device != "cpu" or self.layout != "layer_first":
                raise ValueError("Mapped writes require the pinned layer-first CPU pool")
            buffer, self._mapped_offset = _mapped_host.allocate(dims, self.dtype)
            return buffer

        alloc_func'''),
        ('''    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    jit_transfer_hicache_all_layer(
                        k_ptr_dst=self.k_data_ptrs,''', '''    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if _mapped_host.ENABLED:
            transfer_kv_all_layer(
                src_k_layers=device_pool.k_data_ptrs,
                dst_k_layers=self.k_data_ptrs,
                src_v_layers=device_pool.v_data_ptrs,
                dst_v_layers=self.v_data_ptrs,
                src_indices=device_indices,
                dst_indices=host_indices,
                item_size=self.token_stride_size,
                num_layers=self.layer_num,
                block_quota=1,
                num_warps_per_block=8,
            )
            return
        if io_backend == "kernel":
            if self.layout == "layer_first":
                if self.can_use_jit:
                    jit_transfer_hicache_all_layer(
                        k_ptr_dst=self.k_data_ptrs,'''),
    ], "MHATokenToKVPoolHost")
    result += patch(srt / "managers/cache_controller.py", [
        ('''        op = CacheOperation.merge_ops(self.write_queue)
        host_indices, device_indices = self.move_indices(op)''', '''        from sglang.srt import mapped_host

        op = CacheOperation.merge_ops(self.write_queue)
        if mapped_host.ENABLED:
            host_indices = op.host_indices.to(self.device, non_blocking=True)
            device_indices = op.device_indices
        else:
            host_indices, device_indices = self.move_indices(op)''')
    ])
    (session / "environment/mapped-write.diff").write_text(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
