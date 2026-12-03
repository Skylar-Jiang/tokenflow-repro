"""Keep the Andes reference files verbatim and install a recompute admission adapter."""
from pathlib import Path
import shutil
import sys

from prepare_hybrid import patch


def main(session):
    target = session / "paper-andes-source"
    shutil.copytree(session / "paper-ablation-source", target, ignore=shutil.ignore_patterns("__pycache__"))
    srt = target / "python/sglang/srt"
    reference = srt / "andes_reference"
    shutil.copytree(session / "externals/andes-pinned-python", reference)
    (reference / "__init__.py").touch()
    shutil.copy2(Path(__file__).with_name("andes_adapter.py"), srt / "andes_adapter.py")
    result = patch(srt / "managers/scheduler.py", [
        ("from sglang.srt import full_repro as _full",
         "from sglang.srt import andes_adapter as _andes\nfrom sglang.srt import full_repro as _full"),
        ('''    def _maybe_apply_offload_reschedule_policy(self, trigger_point: str) -> None:
        if self.offload_reschedule_policy is None:''', '''    def _maybe_apply_offload_reschedule_policy(self, trigger_point: str) -> None:
        if _andes.ENABLED:
            if not hasattr(self, "_andes_controller"):
                self._andes_controller = _andes.Controller(self.max_total_num_tokens)
            self._andes_controller.step(self)
        if self.offload_reschedule_policy is None:'''),
        ('''            if self.running_batch.batch_is_full:
                if (
                    not self.enable_priority_preemption''', '''            if (
                _andes.ENABLED and getattr(req, "_andes_can_replace", False)
                and not self.running_batch.is_empty()
            ):
                req.init_next_round_input(self.tree_cache)
                if adder.preempt_to_schedule(req, self.server_args):
                    self.running_batch.batch_is_full = False

            if self.running_batch.batch_is_full:
                if (
                    not self.enable_priority_preemption'''),
    ])
    result += patch(srt / "managers/schedule_policy.py", [
        ("from sglang.srt import full_repro as _full",
         "from sglang.srt import andes_adapter as _andes\nfrom sglang.srt import full_repro as _full"),
        ("        # Iterate running requests to find preemptible requests",
         """        if _andes.ENABLED and not getattr(req, "_andes_can_replace", False):
            return False
        # Iterate running requests to find preemptible requests"""),
        ("            if r not in self.preempt_list and not r.finished()",
         """            if r not in self.preempt_list and not r.finished()
            and (not _andes.ENABLED or getattr(r, "_andes_victim", False))"""),
    ])
    (session / "environment/andes-adapter.diff").write_text(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
