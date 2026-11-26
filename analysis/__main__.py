"""Regenerate the tables and figures of the paper from the runs stored in outputs/.

    python -m analysis              # everything
    python -m analysis rq1 rq2      # selected steps
"""
import argparse
import importlib

STEPS = {
    "rq1": ["fooling_rate", "semantic_distance", "other_properties", "falsity_audit"],
    "rq2": ["ablation"],
    "rq3": ["dominant_metric", "fine_tuning"],
    "appendix": ["surrogate"],
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m analysis", description=__doc__.splitlines()[0])
    parser.add_argument("steps", nargs="*", choices=[*STEPS, *sum(STEPS.values(), [])],
                        help="RQ groups or single analyses (default: all).")
    args = parser.parse_args(argv)
    selected = args.steps or list(STEPS)
    modules = [m for s in selected for m in STEPS.get(s, [s])]
    for name in dict.fromkeys(modules):
        print(f"\n=== {name} ===")
        importlib.import_module(f"analysis.{name}").run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
