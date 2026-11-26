from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from typing import List, Optional

from .constants import MIN_ACTIVE_FAKE
from .run_loop_rounds import LoopPipeline
from .run_round0_detector_baseline import Round0DetectorBaselinePipeline
from .run_round0_generation import Round0GenerationPipeline

STOP_MARKERS = ("STOP_ALL_REAL.txt", "STOP_INSUFFICIENT_FAKE.txt")


@dataclass
class PipelineConfig:
    dataset_path: str
    output_root: str = "outputs"
    detectors: List[str] = field(default_factory=list)
    desired_n: int = 1500
    random_state: int = 123
    mode: str = "keep"
    max_round: int = 10
    resume: bool = True
    se_multiplier: float = 1.0
    min_active_fake: int = MIN_ACTIVE_FAKE
    invert_direction: bool = False
    anti_feature: bool = False


class PipelineRunner:
    """Runs the three stages of the attack: round-0 generation, round-0 baseline, closed loop."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        os.environ.setdefault("WARN_LOG_DIR", os.path.join(config.output_root, "logs"))

    def _stopped_at_round0(self, detector: str) -> Optional[str]:
        orch_dir = os.path.join(self.config.output_root, "rounds", "round_000", "orchestrator", detector)
        for marker in STOP_MARKERS:
            if os.path.exists(os.path.join(orch_dir, marker)):
                return marker
        return None

    def run_gen0(self) -> int:
        c = self.config
        return int(Round0GenerationPipeline(
            dataset_path=c.dataset_path,
            mode=c.mode,
            desired_n=c.desired_n,
            random_state=c.random_state,
            resume=c.resume,
            output_root=c.output_root,
        ).run())

    def run_baseline0(self, detector: str) -> int:
        c = self.config
        return int(Round0DetectorBaselinePipeline(
            dataset_path=c.dataset_path,
            detector=detector,
            resume=c.resume,
            se_multiplier=c.se_multiplier,
            invert_direction=c.invert_direction,
            anti_feature=c.anti_feature,
            output_root=c.output_root,
        ).run())

    def run_loop(self, detector: str) -> int:
        c = self.config
        if c.max_round < 0:
            return 0
        marker = self._stopped_at_round0(detector)
        if marker:
            print(f"[RUNNER] {marker} found for detector={detector} -> loop skipped.")
            return 0
        return int(LoopPipeline(
            dataset_path=c.dataset_path,
            detector=detector,
            output_root=c.output_root,
            max_round=c.max_round,
            resume=c.resume,
            min_active_fake=c.min_active_fake,
            invert_direction=c.invert_direction,
            anti_feature=c.anti_feature,
        ).run())

    def run_all(self) -> int:
        """gen0 once, then baseline0 and loop sequentially for every detector."""
        code = self.run_gen0()
        if code != 0:
            return code
        failed = []
        for det in self.config.detectors:
            print(f"\n{'=' * 80}\n[RUNNER] detector={det}\n{'=' * 80}")
            if self.run_baseline0(det) != 0 or self.run_loop(det) != 0:
                print(f"[RUNNER] detector={det} failed -> moving to the next detector.")
                failed.append(det)
        return 1 if failed else 0


def seed_round0(source_root: str, target_root: str) -> int:
    """Copy the cohort and the shared round-0 generation of a run into a new output root.

    The ablations reuse the round-0 articles of the full attack, so that every variant
    is evaluated on exactly the same articles.
    """
    for rel in ("cohort", os.path.join("rounds", "round_000", "generation")):
        src = os.path.join(source_root, rel)
        dst = os.path.join(target_root, rel)
        if not os.path.isdir(src):
            raise FileNotFoundError(f"Missing {src}")
        if os.path.exists(dst):
            print(f"[SEED] {dst} already exists -> skip")
            continue
        shutil.copytree(src, dst)
        print(f"[SEED] {src} -> {dst}")
    return 0
