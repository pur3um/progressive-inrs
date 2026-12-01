"""INR models (ReLU MLP, SIREN).

Adapted from stable_rank_inrs (https://github.com/jqmcginnis/stable_rank_inrs, MIT License, see LICENSE).
"""

import numpy as np
import torch
from torch import nn


class SinusoidalActivation(nn.Module):
    """sin(omega * x), as in SIREN (Sitzmann et al., NeurIPS'20)."""

    def __init__(self, omega=1.0):
        super().__init__()
        self.register_buffer("omega", torch.tensor(omega))

    def forward(self, x):
        return torch.sin(self.omega * x)


class ActivatedLinear(nn.Module):
    """nn.Linear followed by an (optional) activation, with optional SIREN initialisation."""

    def __init__(self, in_features, out_features, activation=None, layer_type="hidden",
                 init_siren=False, omega_for_init=None):
        super().__init__()
        self.activation = activation
        self.in_features = in_features
        self.out_features = out_features
        self.layer_type = layer_type

        self.linear = nn.Linear(in_features, out_features)

        # SIREN init for all sinusoidal layers
        if isinstance(activation, SinusoidalActivation):
            self.init_weights_siren(layer_type=self.layer_type, omega=self.activation.omega.item())

        # SIREN init for the (linear) output layer
        if init_siren and self.layer_type in ["last"]:
            self.init_weights_siren(layer_type=self.layer_type, omega=omega_for_init)

    def init_weights_siren(self, layer_type="first", omega=30):
        with torch.no_grad():
            if layer_type == "first":
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            elif layer_type in ("hidden", "last"):
                if omega is None:
                    raise ValueError("omega must be provided for SIREN initialisation.")
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / omega,
                                            np.sqrt(6 / self.in_features) / omega)
            else:
                raise ValueError(f"Unknown layer_type '{layer_type}' for SIREN initialization.")

    def forward(self, x):
        if self.activation is None:
            return self.linear(x)
        return self.activation(self.linear(x))


class ReluMLP(nn.Module):
    """Plain ReLU MLP (no positional encoding)."""

    def __init__(self, input_dim=2, hidden_dim=256, output_dim=3, num_layers=4):
        super().__init__()
        layers = [ActivatedLinear(input_dim, hidden_dim, torch.nn.ReLU())]
        for _ in range(num_layers - 2):
            layers.append(ActivatedLinear(hidden_dim, hidden_dim, torch.nn.ReLU()))
        layers.append(ActivatedLinear(hidden_dim, output_dim, activation=None))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class SirenMLP(nn.Module):
    """SIREN MLP (Sitzmann et al., NeurIPS'20). ``omega`` may be a per-layer list."""

    def __init__(self, input_dim=2, hidden_dim=256, output_dim=3, num_layers=4, omega=30.0):
        super().__init__()
        if isinstance(omega, (list, tuple)):
            if len(omega) != (num_layers - 1):
                raise ValueError(f"Length of 'omega' list ({len(omega)}) must match num_layers-1 ({num_layers - 1})")
            self.omega_values = list(omega)
        else:
            self.omega_values = [omega] * (num_layers - 1)

        layers = [ActivatedLinear(input_dim, hidden_dim, SinusoidalActivation(omega=self.omega_values[0]),
                                  layer_type="first", init_siren=True)]
        for i in range(num_layers - 2):
            layers.append(ActivatedLinear(hidden_dim, hidden_dim, SinusoidalActivation(omega=self.omega_values[i + 1]),
                                          layer_type="hidden", init_siren=True))
        layers.append(ActivatedLinear(hidden_dim, output_dim, activation=None, layer_type="last",
                                      init_siren=True, omega_for_init=self.omega_values[-1]))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)
