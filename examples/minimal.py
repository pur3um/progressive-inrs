"""Minimal ProPolar example: fit a 2D image-like signal with a ReLU MLP.

    python examples/minimal.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propolar import ProPolar, RankWSD, split_propolar_params  # noqa: E402


def main(steps: int = 2000, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(2, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 3),
    ).to(device)

    # Target: a smooth + high-frequency pattern on a 128x128 grid.
    g = torch.linspace(-1, 1, 128, device=device)
    xy = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    target = torch.stack([torch.sin(3 * xy[:, 0]), torch.sin(15 * xy[:, 1]), torch.cos(9 * xy.sum(-1))], -1)

    propolar_params, aux_params = split_propolar_params(model)
    optimizer = ProPolar([
        # hidden matrices: rank grows 64 -> 256 (cosine) over the first 80% of training
        dict(params=propolar_params, use_propolar=True, lr=3e-3, momentum=0.95,
             rank_start=64, rank_end=256, warmup_steps=int(0.8 * steps), ns_steps=5),
        # first/last layer + biases: auxiliary Adam
        dict(params=aux_params, use_propolar=False, lr=1e-3, betas=(0.9, 0.95), eps=1e-8),
    ])
    # rank-aware WSD: short warm-up, hold peak LR while the rank grows, then decay
    scheduler = RankWSD(optimizer, total_iters=steps, warmup_steps=int(0.01 * steps),
                        decay_start_step=int(0.8 * steps), min_lr_ratio=0.1)

    for step in range(steps):
        scheduler.step(step)
        loss = ((model(xy) - target) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 200 == 0 or step == steps - 1:
            psnr = -10 * torch.log10(loss.detach())
            rank = optimizer.param_groups[0]["current_rank"]
            print(f"step {step:5d}  loss {loss.item():.6f}  psnr {psnr.item():6.2f}  rank {rank}")


if __name__ == "__main__":
    main()
