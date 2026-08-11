"""A compact, full-resolution convolutional BiLSTM CTC recognizer."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalConvBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = value
        value = self.conv(value.transpose(1, 2)).transpose(1, 2)
        value = self.dropout(F.gelu(self.norm(value)))
        return residual + value


class GlossCTCRecognizer(nn.Module):
    """Emit one fixed-vocabulary gloss distribution per original input frame."""

    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        model_dim: int = 256,
        conv_layers: int = 3,
        conv_kernel: int = 5,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.vocab_size = int(vocab_size)
        self.model_dim = int(model_dim)
        self.conv_layers = int(conv_layers)
        self.conv_kernel = int(conv_kernel)
        self.lstm_hidden = int(lstm_hidden)
        self.lstm_layers = int(lstm_layers)
        self.dropout_probability = float(dropout)

        self.input_projection = nn.Sequential(
            nn.Linear(self.input_dim, self.model_dim),
            nn.LayerNorm(self.model_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_probability),
        )
        self.temporal_blocks = nn.ModuleList(
            [
                TemporalConvBlock(
                    self.model_dim,
                    kernel_size=self.conv_kernel,
                    dropout=self.dropout_probability,
                )
                for _ in range(self.conv_layers)
            ]
        )
        self.lstm = nn.LSTM(
            input_size=self.model_dim,
            hidden_size=self.lstm_hidden,
            num_layers=self.lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout_probability if self.lstm_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(self.dropout_probability)
        self.classifier = nn.Linear(self.lstm_hidden * 2, self.vocab_size)

    def config(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "vocab_size": self.vocab_size,
            "model_dim": self.model_dim,
            "conv_layers": self.conv_layers,
            "conv_kernel": self.conv_kernel,
            "lstm_hidden": self.lstm_hidden,
            "lstm_layers": self.lstm_layers,
            "dropout": self.dropout_probability,
        }

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"Expected features [B,T,D], got {tuple(features.shape)}")
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input dimension {self.input_dim}, got {features.shape[-1]}"
            )
        device_lengths = lengths.to(device=features.device)
        mask = (
            torch.arange(features.shape[1], device=features.device).unsqueeze(0)
            < device_lengths.unsqueeze(1)
        ).unsqueeze(-1)

        value = self.input_projection(features) * mask.to(features.dtype)
        for block in self.temporal_blocks:
            value = block(value) * mask.to(value.dtype)

        packed = nn.utils.rnn.pack_padded_sequence(
            value,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        value, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=features.shape[1],
        )
        return self.classifier(self.dropout(value))

    def log_probabilities(
        self, features: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        return F.log_softmax(self(features, lengths).float(), dim=-1)
