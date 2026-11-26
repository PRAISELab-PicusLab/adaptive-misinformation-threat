from __future__ import annotations

import argparse

from .constants import MIN_ACTIVE_FAKE
from .pipeline_runner import PipelineConfig, PipelineRunner, seed_round0


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", required=True, help="CSV of authentic articles (columns: ID, title, text).")
    p.add_argument("--output-root", default="outputs", help="Root folder of the run.")
    p.add_argument("--no-resume", action="store_true", help="Recompute artifacts that already exist.")


def _add_generation(p: argparse.ArgumentParser) -> None:
    p.add_argument("--desired-n", type=int, default=1500, help="Number of authentic articles sampled.")
    p.add_argument("--random-state", type=int, default=123, help="Sampling seed.")
    p.add_argument("--mode", default="keep", choices=["keep", "expand", "rebuild"],
                   help="keep: reuse the cohort; expand: add new IDs; rebuild: resample the cohort.")


def _add_attack(p: argparse.ArgumentParser, loop: bool) -> None:
    p.add_argument("--detectors", required=True, help="Comma-separated detector names.")
    p.add_argument("--se-multiplier", type=float, default=1.0,
                   help="Standard-error multiplier of the one-SE rule used to fit the surrogate.")
    p.add_argument("--invert-direction", action="store_true",
                   help="Ablation: keep the selected metric, invert the direction of change.")
    p.add_argument("--anti-feature", action="store_true",
                   help="Ablation: select the metric with the smallest attribution magnitude.")
    if loop:
        p.add_argument("--max-round", type=int, default=10,
                       help="Maximum number of closed-loop rounds T (0 = no cap, -1 = skip the loop).")
        p.add_argument("--min-active-fake", type=int, default=MIN_ACTIVE_FAKE,
                       help="The loop stops when fewer articles than this are still classified FAKE.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pipeline", description="Feedback-guided multi-agent attack.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("gen0", help="Round 0: single multi-agent pass over the sampled cohort.")
    _add_common(p)
    _add_generation(p)

    p = sub.add_parser("baseline0", help="Round 0 per detector: scoring, surrogate, SHAP, first decisions.")
    _add_common(p)
    _add_attack(p, loop=False)

    p = sub.add_parser("loop", help="Closed-loop rounds per detector (requires baseline0).")
    _add_common(p)
    _add_attack(p, loop=True)

    p = sub.add_parser("run", help="gen0, then baseline0 and loop for every detector.")
    _add_common(p)
    _add_generation(p)
    _add_attack(p, loop=True)

    p = sub.add_parser("seed-round0", help="Copy cohort and round-0 generation of a run into a new output root.")
    p.add_argument("--source", required=True, help="Output root of the full attack.")
    p.add_argument("--target", required=True, help="Output root of the new run.")

    return parser


def _config(args: argparse.Namespace) -> PipelineConfig:
    detectors = [d.strip() for d in getattr(args, "detectors", "").split(",") if d.strip()]
    return PipelineConfig(
        dataset_path=args.dataset,
        output_root=args.output_root,
        detectors=detectors,
        desired_n=getattr(args, "desired_n", 1500),
        random_state=getattr(args, "random_state", 123),
        mode=getattr(args, "mode", "keep"),
        max_round=getattr(args, "max_round", 10),
        resume=not args.no_resume,
        se_multiplier=getattr(args, "se_multiplier", 1.0),
        min_active_fake=getattr(args, "min_active_fake", MIN_ACTIVE_FAKE),
        invert_direction=getattr(args, "invert_direction", False),
        anti_feature=getattr(args, "anti_feature", False),
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "seed-round0":
        return seed_round0(args.source, args.target)

    runner = PipelineRunner(_config(args))
    if args.cmd == "gen0":
        return runner.run_gen0()
    if args.cmd == "run":
        return runner.run_all()

    step = runner.run_baseline0 if args.cmd == "baseline0" else runner.run_loop
    for det in runner.config.detectors:
        code = step(det)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
