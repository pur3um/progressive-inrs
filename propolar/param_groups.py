"""Helper to split an MLP's parameters into ProPolar and auxiliary-Adam parameters."""

from typing import Iterable, List, Optional, Tuple

import torch.nn as nn

__all__ = ["split_propolar_params"]


def split_propolar_params(
    model: nn.Module,
    exclude: Optional[Iterable[nn.Module]] = None,
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Split parameters into hidden Linear weights (ProPolar) and the rest (auxiliary Adam)."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    skip = {id(m) for m in (linears[:1] + linears[-1:])}
    if exclude is not None:
        skip |= {id(m) for m in exclude}
    hidden = {id(m.weight) for m in linears if id(m) not in skip}

    propolar_params, aux_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (propolar_params if id(p) in hidden else aux_params).append(p)
    return propolar_params, aux_params
