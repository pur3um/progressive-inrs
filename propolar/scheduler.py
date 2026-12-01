"""Rank-aware Warmup-Stable-Decay learning-rate schedule."""

from typing import Dict, List, Optional

import torch

__all__ = ["rank_wsd_ratio", "RankWSD"]


def _resolve_decay_start(total_iters: int, warmup_steps: int, decay_start_step: Optional[int]) -> int:
    if decay_start_step is None:
        decay_start_step = max(warmup_steps, int(round(0.8 * total_iters)))
    decay_start_step = max(warmup_steps, int(decay_start_step))
    return min(total_iters - 1, decay_start_step)


def rank_wsd_ratio(
    step: int,
    total_iters: int,
    warmup_steps: int = 0,
    decay_start_step: Optional[int] = None,
    min_lr_ratio: float = 0.1,
) -> float:
    """LR multiplier at 0-indexed ``step``."""
    total_iters = int(total_iters)
    warmup_steps = min(int(warmup_steps), max(0, total_iters - 1))
    decay_start = _resolve_decay_start(total_iters, warmup_steps, decay_start_step)
    decay_span = max(1, (total_iters - 1) - decay_start)

    step = int(max(0, step))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if step < decay_start:
        return 1.0
    decay_step = min(max(step - decay_start, 0), decay_span)
    progress = float(decay_step) / float(decay_span)
    return 1.0 - (1.0 - float(min_lr_ratio)) * progress


class RankWSD:
    """Rank-aware WSD schedule; call ``step(global_step)`` before ``optimizer.step()``."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_iters: int,
        warmup_steps: int = 0,
        decay_start_step: Optional[int] = None,
        min_lr_ratio: float = 0.1,
    ) -> None:
        if total_iters <= 0:
            raise ValueError(f"total_iters must be > 0, got {total_iters}")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
        self.optimizer = optimizer
        self.total_iters = int(total_iters)
        self.warmup_steps = min(int(warmup_steps), max(0, self.total_iters - 1))
        self.decay_start_step = _resolve_decay_start(self.total_iters, self.warmup_steps, decay_start_step)
        self.min_lr_ratio = float(min_lr_ratio)
        self.base_lrs: List[float] = [float(g["lr"]) for g in optimizer.param_groups]
        self._step = 0

    def ratio(self, step: int) -> float:
        return rank_wsd_ratio(step, self.total_iters, self.warmup_steps, self.decay_start_step, self.min_lr_ratio)

    def step(self, global_step: Optional[int] = None) -> Dict[str, float]:
        if global_step is None:
            global_step = self._step
            self._step += 1
        r = self.ratio(global_step)
        for g, base in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = base * r
        return {"lr_ratio": r, "lrs": [g["lr"] for g in self.optimizer.param_groups]}

    def get_last_lr(self) -> List[float]:
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "optimizer"}

    def load_state_dict(self, state: dict) -> None:
        self.__dict__.update(state)

    def describe(self) -> str:
        return (
            f"[RankWSD] total_iters={self.total_iters} warmup_steps={self.warmup_steps} "
            f"decay_start_step={self.decay_start_step} min_lr_ratio={self.min_lr_ratio:.6g}"
        )
