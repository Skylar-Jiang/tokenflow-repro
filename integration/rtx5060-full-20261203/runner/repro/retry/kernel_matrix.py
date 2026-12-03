"""Run a separate HiCache kernel-backend overlap retry."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "full"))
import matrix

PILOT = "kernel-pilot"
LONG = "kernel-ablation"


def main():
    phase = sys.argv[2]
    group_names = ["wall1000", "nooverlap"]
    matrix.PHASE[PILOT] = (group_names, ["stress"], 1, True, 12288)
    matrix.PHASE[LONG] = (["wall1000", "nooffload", "nowritethrough", "nooverlap"],
                          ["long"], 3, True, 12288)
    matrix.PHASE["hybrid-pilot"] = (group_names, ["stress", "migration"], 1, True, 12288)
    matrix.PHASE["hybrid-ablation"] = (["wall1000", "nooffload", "nowritethrough", "nooverlap"],
                                       ["long"], 3, True, 12288)
    matrix.PHASE["hybrid-batched-pilot"] = matrix.PHASE["hybrid-pilot"]
    matrix.PHASE["hybrid-batched-ablation"] = matrix.PHASE["hybrid-ablation"]
    for key in (*group_names, "nowritethrough"):
        flags, env = matrix.variants[key]
        if phase.startswith("kernel-"):
            flags = list(flags)
            flags[flags.index("--hicache-io-backend") + 1] = "kernel"
        else:
            env = dict(env, SGLANG_REPRO_MAPPED_WRITE="1")
        matrix.variants[key] = (flags, env)
    matrix.variants["andes"] = (matrix.CHUNK + matrix.PRIORITY + [
        "--priority-scheduling-preemption-threshold", "0",
        "--kv-offload-default-output-speed", "20",
    ], {"SGLANG_REPRO_ANDES": "1"})
    matrix.PHASE["andes-pilot"] = (["andes"], ["smoke", "short"], 1, True, 24576)
    matrix.PHASE["andes-controlled"] = (["andes"], ["short", "long", "poisson2", "poisson4"], 3, True, 24576)
    matrix.PHASE["andes-trace"] = (["andes"], ["trace"], 1, True, 24576)
    matrix.PHASE["andes-azure"] = (matrix.MAIN + ["andes"], ["azure-production"], 1, True, 24576)
    try:
        matrix.main()
    except SystemExit as status:
        if status.code != 0 or phase != "andes-pilot":
            raise
    if phase == "andes-pilot":
        source = Path(sys.argv[1]) / "logs/andes-pilot-repeat1/andes"
        event_count = sum(line.count('"andes_policy"') for file in source.glob("events.*")
                          for line in file.open())
        print(f"Andes policy samples: {event_count}")
        if event_count == 0:
            raise SystemExit("Andes pilot produced no observed scheduler decision")


if __name__ == "__main__":
    main()
