"""Person 3 — Configurable Feedforward Neural Network (Part C2)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def initialize_linear_weights(layer: nn.Linear, init_method: str, is_output: bool = False) -> None:
    """Initialize Linear layer weights with Kaiming/He or Xavier initialization."""
    method = init_method.lower()
    if method in ("kaiming", "he"):
        if is_output:
            # Output layer has linear logits (no ReLU after it)
            nn.init.xavier_uniform_(layer.weight)
        else:
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
    elif method == "xavier":
        gain = 1.0 if is_output else nn.init.calculate_gain("relu")
        nn.init.xavier_uniform_(layer.weight, gain=gain)
    else:
        raise ValueError(f"Unsupported init_method '{init_method}'. Use 'kaiming'/'he' or 'xavier'.")

    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class FeedforwardNN(nn.Module):
    """Configurable Multi-Layer Perceptron with ReLU hidden layers and raw logit output."""

    def __init__(
        self,
        input_dim: int = 784,
        hidden_layers: Sequence[int] = (128, 128),
        output_dim: int = 10,
        init_method: str = "kaiming",
    ) -> None:
        super().__init__()
        if len(hidden_layers) < 1:
            raise ValueError("FeedforwardNN requires at least one hidden layer.")
        if any(width <= 0 for width in hidden_layers):
            raise ValueError("All hidden layer widths must be positive integers.")

        self.input_dim = int(input_dim)
        self.hidden_layers = [int(w) for w in hidden_layers]
        self.output_dim = int(output_dim)
        self.init_method = init_method

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for hidden_dim in self.hidden_layers:
            linear = nn.Linear(in_features, hidden_dim)
            initialize_linear_weights(linear, init_method=init_method, is_output=False)
            layers.append(linear)
            layers.append(nn.ReLU())
            in_features = hidden_dim

        output_layer = nn.Linear(in_features, self.output_dim)
        initialize_linear_weights(output_layer, init_method=init_method, is_output=True)
        layers.append(output_layer)

        self.network = nn.Sequential(*layers)

    @classmethod
    def from_uniform_width(
        cls,
        num_hidden_layers: int = 2,
        neurons_per_layer: int = 128,
        input_dim: int = 784,
        output_dim: int = 10,
        init_method: str = "kaiming",
    ) -> "FeedforwardNN":
        """Construct an MLP with uniform hidden layer widths."""
        return cls(
            input_dim=input_dim,
            hidden_layers=[neurons_per_layer] * num_hidden_layers,
            output_dim=output_dim,
            init_method=init_method,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for input batch (accepts (B, 784) or (B, 1, 28, 28))."""
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)

    def num_parameters(self) -> int:
        """Return total trainable parameter count."""
        return count_trainable_parameters(self)
