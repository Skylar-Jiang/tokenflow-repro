"""Prepare the cache-eviction repair used in the ablation and innovation runs."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import sys


def main(session):
    old = session/"paper-profiled-source"
    target = session/"paper-ablation-source"
    shutil.copytree(old,target,ignore=shutil.ignore_patterns("__pycache__"))
    relative = Path("python/sglang/srt/mem_cache/hiradix_cache.py")
    p = target/relative
    before = p.read_text()
    current = before
    replacements = [
        ("""            if x == self.root_node:
                break
            # only evict the host value of evicted nodes
            if not x.evicted:
                continue
""", """            # A parent can appear more than once in the heap as children
            # disappear. Revalidate membership before releasing Host slots.
            if x is self.root_node or x not in self.evictable_host_leaves:
                continue
            if not x.evicted or x.lock_ref or x.children:
                continue
            parent = x.parent
            key = self.get_child_key_fn(x.key)
            if parent is None or parent.children.get(key) is not x:
                self.evictable_host_leaves.discard(x)
                continue
"""),
        ("""            key = self.get_child_key_fn(x.key)
            v = x.parent.children.pop(key, None)
            assert v == x, f"parent does not have child key, {key}"
            if x in self.evictable_host_leaves:
                self.evictable_host_leaves.remove(x)
            self._update_host_leaf_status(x.parent)

            if len(x.parent.children) == 0 and x.parent.evicted:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))
""", """            del parent.children[key]
            self.evictable_host_leaves.remove(x)
            self._update_host_leaf_status(parent)

            if not parent.children and parent in self.evictable_host_leaves:
                new_priority = self.eviction_strategy.get_priority(parent)
                heapq.heappush(eviction_heap, (new_priority, parent))
"""),
        ("""                    num_evicted += self.write_backup(x, write_back=True)
                    write_back_nodes.append(x)
""", """                    written = self.write_backup(x, write_back=True)
                    if not written:
                        # A full/locked Host pool is not a successful write-back.
                        # Keep the tree valid and let admission/retraction retry.
                        continue
                    num_evicted += written
                    write_back_nodes.append(x)
"""),
    ]
    for needle, replacement in replacements:
        assert current.count(needle) == 1
        current = current.replace(needle, replacement)
    p.write_text(current)
    (session/"environment/host-eviction.diff").write_text("".join(difflib.unified_diff(
        before.splitlines(True),current.splitlines(True),str(old/relative),str(p))))
    (session/"environment/host-eviction-sha256.json").write_text(json.dumps(
        {"before":hashlib.sha256(before.encode()).hexdigest(),
         "after":hashlib.sha256(current.encode()).hexdigest()},indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
