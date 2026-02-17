from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ConvLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        use_batchnorm: bool,
        dropout_prob: float,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        with_pool: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=not use_batchnorm,
            )
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        if dropout_prob > 0:
            layers.append(nn.Dropout2d(dropout_prob))
        if with_pool:
            layers.append(nn.MaxPool2d(kernel_size=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.block(x)


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, *, use_batchnorm: bool, dropout_prob: float) -> None:
        super().__init__()
        self.conv1 = ConvLayer(
            channels,
            channels,
            use_batchnorm=use_batchnorm,
            dropout_prob=dropout_prob,
            with_pool=False,
        )
        self.conv2 = ConvLayer(
            channels,
            channels,
            use_batchnorm=use_batchnorm,
            dropout_prob=dropout_prob,
            with_pool=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return x + self.conv2(self.conv1(x))


class CNNClassifier(nn.Module):
    def __init__(
        self,
        *,
        dropout_prob: float = 0.0,
        use_residual: bool = False,
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()
        self.use_residual = use_residual

        self.conv_stack = nn.Sequential(
            ConvLayer(
                1,
                32,
                use_batchnorm=use_batchnorm,
                dropout_prob=dropout_prob,
                with_pool=True,
            ),
            ConvLayer(
                32,
                64,
                use_batchnorm=use_batchnorm,
                dropout_prob=dropout_prob,
                with_pool=True,
            ),
        )
        self.residual_block = (
            ResidualUnit(64, use_batchnorm=use_batchnorm, dropout_prob=dropout_prob)
            if use_residual
            else nn.Identity()
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob) if dropout_prob > 0 else nn.Identity(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = self.conv_stack(x)
        x = self.residual_block(x)
        x = self.flatten(x)
        return self.fc(x)


class RNNClassifier(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout_prob: float = 0.0,
        use_layernorm: bool = False,
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        self.use_residual = use_residual
        self.use_layernorm = use_layernorm

        self.lstm = nn.LSTM(
            input_size=28,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout_prob if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout_prob) if dropout_prob > 0 else nn.Identity()
        self.layernorm = nn.LayerNorm(hidden_size) if use_layernorm else nn.Identity()
        self.skip_projection = (
            nn.Sequential(
                nn.Flatten(),
                nn.Linear(28 * 28, hidden_size),
            )
            if use_residual
            else nn.Identity()
        )
        self.classifier = nn.Linear(hidden_size, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        # x: (batch, 1, 28, 28)
        x_seq = x.squeeze(1)  # (batch, 28, 28)
        outputs, (hidden, _) = self.lstm(x_seq)
        last_hidden = hidden[-1]
        last_hidden = self.dropout(last_hidden)
        last_hidden = self.layernorm(last_hidden)
        if self.use_residual:
            residual = self.skip_projection(x)
            last_hidden = last_hidden + residual
        return self.classifier(last_hidden)


@dataclass
class ModelConfig:
    name: str
    label: str
    architecture: str
    kwargs: Optional[dict]


def build_model(config: ModelConfig) -> nn.Module:
    kwargs = config.kwargs or {}
    if config.architecture == "cnn":
        return CNNClassifier(**kwargs)
    if config.architecture == "rnn":
        return RNNClassifier(**kwargs)
    raise ValueError(f"Unsupported architecture: {config.architecture}")
