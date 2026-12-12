"""Person 3 — Custom Convolutional Neural Network (Part E1)."""

from __future__ import annotations

import torch
import torch.nn as nn

from person3.models.feedforward import count_trainable_parameters


class MNISTCNN(nn.Module):
    """Convolutional Neural Network for 1x28x28 MNIST images."""

    def __init__(
        self,
        num_classes: int = 10,
        conv1_channels: int = 32,
        conv2_channels: int = 64,
        fc_hidden: int = 128,
        init_method: str = "kaiming",
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.init_method = init_method

        self.features = nn.Sequential(
            nn.Conv2d(1, conv1_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28 -> 14x14
            nn.Conv2d(conv1_channels, conv2_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14x14 -> 7x7
        )

        flattened_dim = conv2_channels * 7 * 7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_dim, fc_hidden),
            nn.ReLU(),
            nn.Linear(fc_hidden, self.num_classes),
        )

        self._initialize_weights(init_method)

    def _initialize_weights(self, init_method: str) -> None:
        method = init_method.lower()
        linear_layers = [m for m in self.classifier if isinstance(m, nn.Linear)]
        last_linear = linear_layers[-1]

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                if method in ("kaiming", "he"):
                    nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                elif method == "xavier":
                    nn.init.xavier_uniform_(module.weight, gain=nn.init.calculate_gain("relu"))
                else:
                    raise ValueError(f"Unsupported init_method '{init_method}'.")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                is_output = module is last_linear
                if method in ("kaiming", "he"):
                    if is_output:
                        nn.init.xavier_uniform_(module.weight)
                    else:
                        nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                elif method == "xavier":
                    gain = 1.0 if is_output else nn.init.calculate_gain("relu")
                    nn.init.xavier_uniform_(module.weight, gain=gain)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on (B, 1, 28, 28) images, returning raw logits (B, 10)."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        features = self.features(x)
        return self.classifier(features)

    def num_parameters(self) -> int:
        """Return total trainable parameter count."""
        return count_trainable_parameters(self)
