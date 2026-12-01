"""ProPolar: low-rank polar updates with a progressively increasing rank."""

import math
import statistics
from typing import Iterable

import torch

__all__ = ["ProPolar", "get_cosine_rank", "lowrank_polar"]


# --------------------------------------------------------------------------- linear algebra
def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int,
    eps: float = 1e-7,
    use_bfloat16: bool = True,
) -> torch.Tensor:
    """Quintic Newton-Schulz iteration approximating the polar factor of G."""
    assert G.ndim == 2

    a, b, c = (3.4445, -4.7750, 2.0315)

    compute_dtype = torch.bfloat16 if (use_bfloat16 and G.is_cuda) else torch.float32
    X = G.to(dtype=compute_dtype)

    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.mT
        transposed = True

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)

    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT

    return X.to(dtype=G.dtype)


@torch.no_grad()
def lowrank_polar(
    G: torch.Tensor,
    steps: int = 5,
    rank: int = 200,
    oversample: int = 4,
    eps: float = 1e-6,
    small_ns_bfloat16: bool = False,
    rescale: bool = False,
) -> torch.Tensor:
    """Low-rank approximation of the polar factor of G."""
    assert G.ndim == 2, "Expected a 2D matrix after any conv flattening."

    if rank <= 0:
        return torch.zeros_like(G)

    X = G.float()
    transposed = False

    if X.size(-2) > X.size(-1):
        X = X.mT
        transposed = True

    m, n = X.shape
    r = min(m, n)
    sketch_dim = min(rank + max(0, oversample), r)

    if sketch_dim >= r:
        Z = zeropower_via_newtonschulz5(X, steps=steps, eps=eps, use_bfloat16=small_ns_bfloat16).float()
        if transposed:
            Z = Z.mT
        return Z.type_as(G)

    Omega = torch.randn(n, sketch_dim, device=X.device, dtype=X.dtype)
    Y = X @ Omega

    Q, _ = torch.linalg.qr(Y, mode="reduced")
    B = Q.mT @ X

    S = zeropower_via_newtonschulz5(B, steps=steps, eps=eps, use_bfloat16=small_ns_bfloat16).float()

    Z = Q @ S

    if rescale and sketch_dim > 0:
        Z = Z * math.sqrt(float(r) / float(sketch_dim))

    if transposed:
        Z = Z.mT

    return Z.type_as(G)


# --------------------------------------------------------------------------- rank schedule
def _round_up_to_multiple(value: int, multiple: int = 8) -> int:
    multiple = max(1, int(multiple))
    return int(math.ceil(int(value) / float(multiple)) * multiple)


def _clamp_rank(value: int, floor_rank: int, ceil_rank: int) -> int:
    floor_rank = int(floor_rank)
    ceil_rank = max(floor_rank, int(ceil_rank))
    return max(floor_rank, min(int(value), ceil_rank))


def get_cosine_rank(step: int, start_rank: int, end_rank: int, warmup_steps: int) -> int:
    """Rank at a given step of the cosine rank schedule."""
    step = int(step)
    start_rank = int(start_rank)
    end_rank = int(end_rank)
    warmup_steps = int(warmup_steps)

    if warmup_steps <= 1:
        return end_rank
    if step <= 1:
        return start_rank
    if step >= warmup_steps:
        return end_rank

    t = (step - 1) / float(warmup_steps - 1)
    progress = 0.5 * (1.0 - math.cos(math.pi * t))

    rank = start_rank + (end_rank - start_rank) * progress
    return int(round(rank))


# --------------------------------------------------------------------------- update rules
def _as_matrix(update: torch.Tensor) -> torch.Tensor:
    if update.ndim == 4:
        update = update.view(len(update), -1)
    elif update.ndim > 2:
        update = update.view(update.shape[0], -1)
    elif update.ndim < 2:
        update = update.view(1, -1)
    return update


@torch.no_grad()
def build_search_matrix(grad, momentum, beta=0.95, nesterov=True) -> torch.Tensor:
    """Update momentum in place and return the (Nesterov) search matrix."""
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    return _as_matrix(update)


@torch.no_grad()
def preview_search_matrix(grad, momentum, beta=0.95, nesterov=True) -> torch.Tensor:
    """Same as build_search_matrix but without mutating the live buffers."""
    momentum_preview = momentum.detach().clone()
    grad_preview = grad.detach().clone()
    momentum_preview.lerp_(grad_preview, 1 - beta)
    update = grad_preview.lerp_(momentum_preview, beta) if nesterov else momentum_preview
    return _as_matrix(update)


@torch.no_grad()
def choose_auto_rank_start(
    update: torch.Tensor,
    floor_rank: int,
    probe_rank: int,
    energy_tau: float = 0.90,
    round_multiple: int = 8,
    eps: float = 1e-12,
) -> int:
    """Estimate a starting rank from the energy spectrum of a matrix (None if not measurable)."""
    assert update.ndim == 2

    X = update.float()
    if not bool(torch.isfinite(X).all()):
        return None
    if X.size(-2) > X.size(-1):
        X = X.mT

    m, n = X.shape
    limit = min(m, n)
    floor_rank = max(1, min(int(floor_rank), limit))
    probe_rank = max(floor_rank, min(int(probe_rank), limit))

    Omega = torch.randn(n, probe_rank, device=X.device, dtype=X.dtype)
    Y = X @ Omega

    Q, _ = torch.linalg.qr(Y, mode="reduced")
    B = Q.mT @ X

    svals = torch.linalg.svdvals(B.float())
    if svals.numel() == 0:
        return floor_rank

    capture = torch.cumsum(svals.square(), dim=0) / ((X.square().sum()) + eps)

    if float(capture[-1].item()) < float(energy_tau):
        return probe_rank

    threshold = torch.tensor(float(energy_tau), device=capture.device, dtype=capture.dtype)
    r_hat = int(torch.searchsorted(capture, threshold).item()) + 1
    r_hat = max(floor_rank, r_hat)
    r_hat = min(r_hat, probe_rank)
    r_hat = _round_up_to_multiple(r_hat, round_multiple)
    return _clamp_rank(r_hat, floor_rank, probe_rank)


@torch.no_grad()
def propolar_update(
    grad: torch.Tensor,
    momentum: torch.Tensor,
    rank: int,
    beta: float = 0.95,
    ns_steps: int = 5,
    nesterov: bool = True,
    oversample: int = 4,
    lowrank_rescale: bool = False,
    eps: float = 1e-6,
    small_ns_bfloat16: bool = False,
) -> torch.Tensor:
    update = build_search_matrix(grad, momentum, beta=beta, nesterov=nesterov)
    update = lowrank_polar(
        update,
        steps=ns_steps,
        rank=rank,
        oversample=oversample,
        eps=eps,
        small_ns_bfloat16=small_ns_bfloat16,
        rescale=lowrank_rescale,
    )
    update *= max(1.0, update.size(-2) / update.size(-1)) ** 0.5
    return update


def adam_update(grad, buf1, buf2, step, betas, eps):
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0] ** step)
    buf2c = buf2 / (1 - betas[1] ** step)
    return buf1c / (buf2c.sqrt() + eps)


# --------------------------------------------------------------------------- optimizer
class ProPolar(torch.optim.Optimizer):
    """ProPolar for 2D hidden weights; auxiliary Adam for the remaining parameters."""

    def __init__(self, param_groups: Iterable[dict]):
        normalized_groups = []
        for group in param_groups:
            g = dict(group)
            assert "use_propolar" in g, "Each param group must include use_propolar=True/False."

            if g["use_propolar"]:
                g.setdefault("lr", 3e-3)
                g.setdefault("momentum", 0.95)
                g.setdefault("weight_decay", 0.0)
                g.setdefault("ns_steps", 5)
                g.setdefault("nesterov", True)
                if "rank_start" not in g and "rank" not in g:
                    raise ValueError("ProPolar group needs rank_start (and optionally rank_end).")
                g.setdefault("rank_start", g.get("rank"))
                g.setdefault("rank", g["rank_start"])
                g.setdefault("rank_end", g["rank_start"])
                g.setdefault("warmup_steps", 1)
                g.setdefault("oversample", 4)
                g.setdefault("lowrank_rescale", False)
                g.setdefault("eps", 1e-6)
                g.setdefault("small_ns_bfloat16", False)
                g.setdefault("step", 0)
                g.setdefault("current_rank", g["rank_start"])
                g.setdefault("current_target_rank", int(g["rank_end"]))
                g.setdefault("rank_saturated", False)

                g.setdefault("auto_init_rank_start", False)
                g.setdefault("init_probe_steps", 8)
                g.setdefault("init_energy", 0.90)
                g.setdefault("init_round_multiple", 8)
                g.setdefault("auto_rank_start_final", None)
                g.setdefault("_init_rank_candidates", [])
            else:
                g.setdefault("lr", 3e-4)
                g.setdefault("betas", (0.9, 0.95))
                g.setdefault("eps", 1e-10)
                g.setdefault("weight_decay", 0.0)

            normalized_groups.append(g)

        super().__init__(normalized_groups, dict())

    @staticmethod
    def _auto_rank_start(group):
        """Aggregate the measured candidates into a starting rank."""
        start = int(statistics.median(group["_init_rank_candidates"]))
        start = min(int(group["rank_end"]), max(int(group["rank"]), start))
        return _clamp_rank(
            _round_up_to_multiple(start, int(group["init_round_multiple"])),
            int(group["rank"]),
            max(int(group["rank"]), int(group["rank_end"])),
        )

    def _probe_rank_start(self, group, group_step):
        """Measure the starting rank during the first steps."""
        if group_step <= int(group["init_probe_steps"]):
            step_candidates = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p)
                search_matrix = preview_search_matrix(
                    p.grad, state["momentum_buffer"], beta=group["momentum"], nesterov=group["nesterov"]
                )
                candidate = choose_auto_rank_start(
                    search_matrix,
                    floor_rank=group["rank"],
                    probe_rank=group["rank_end"],
                    energy_tau=group["init_energy"],
                    round_multiple=group["init_round_multiple"],
                )
                if candidate is not None:
                    step_candidates.append(int(candidate))

            if step_candidates:
                step_median = int(statistics.median(step_candidates))
                step_median = min(int(group["rank_end"]), max(int(group["rank"]), step_median))
                group["_init_rank_candidates"].append(step_median)
            if group["_init_rank_candidates"]:
                group["rank_start"] = self._auto_rank_start(group)
            else:
                group["rank_start"] = max(int(group["rank"]), int(group["rank_end"]))

        if group_step == int(group["init_probe_steps"]):
            if group["_init_rank_candidates"]:
                final_start = self._auto_rank_start(group)
            else:
                final_start = max(int(group["rank"]), int(group["rank_end"]))
            group["auto_rank_start_final"] = final_start
            group["rank_start"] = final_start

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_propolar"]:
                group_step = int(group.get("step", 0)) + 1
                group["step"] = group_step

                if bool(group.get("auto_init_rank_start", False)) and group.get("auto_rank_start_final") is None:
                    self._probe_rank_start(group, group_step)

                scheduled_rank = get_cosine_rank(
                    step=group_step,
                    start_rank=group["rank_start"],
                    end_rank=group["rank_end"],
                    warmup_steps=group["warmup_steps"],
                )
                applied_rank = min(max(int(group["rank"]), int(scheduled_rank)), int(group["rank_end"]))
                target_rank = int(group["rank_end"])

                group["current_rank"] = applied_rank
                group["current_target_rank"] = target_rank
                group["rank_saturated"] = applied_rank >= target_rank

                for p in group["params"]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)

                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)

                    update = propolar_update(
                        p.grad,
                        state["momentum_buffer"],
                        rank=applied_rank,
                        beta=group["momentum"],
                        ns_steps=group["ns_steps"],
                        nesterov=group["nesterov"],
                        oversample=group["oversample"],
                        lowrank_rescale=group["lowrank_rescale"],
                        eps=group["eps"],
                        small_ns_bfloat16=group["small_ns_bfloat16"],
                    )

                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update.reshape(p.shape), alpha=-group["lr"])
            else:
                for p in group["params"]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)

                    state = self.state[p]
                    if len(state) == 0:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0

                    state["step"] += 1
                    update = adam_update(
                        p.grad, state["exp_avg"], state["exp_avg_sq"], state["step"], group["betas"], group["eps"]
                    )

                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])

        return loss
