"""The two trainable parts. Whisper's own weights never change; both start as "do nothing".

`Mapper`  the paper's method (Section 4.3): h~ = h + alpha * f(h) on the encoder's output, where f is
          layer norm plus a two-layer MLP. It is small and trains on cached features in minutes, but it
          sees one 20 ms frame at a time and only after the encoder has finished.
`Lora`    low-rank changes to the encoder's own linear layers. Slower to train, because the encoder has to
          run every step, but it can change how the sound itself is read.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

LORA_LAYERS = ("query", "key", "value", "out", "fc1", "fc2")


class Mapper(nn.Module):
    def __init__(self, state: int, hidden: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(state)
        self.fc1, self.fc2 = nn.Linear(state, hidden or state), nn.Linear(hidden or state, state)
        self.alpha, self.drop = nn.Parameter(torch.ones(())), nn.Dropout(dropout)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.alpha * self.fc2(self.drop(F.gelu(self.fc1(self.ln(h)))))


class LoraLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, scale: float, dropout: float):
        super().__init__()
        self.base, self.scale, self.drop = base, scale, nn.Dropout(dropout)
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / rank ** 0.5 / base.in_features ** 0.5)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        y = x
        if self.training and self.drop.p:     # one mask per recording, not per frame: a third less training time
            y = x * self.drop(x.new_ones(x.shape[0], 1, x.shape[-1]))
        return self.base(x) + self.scale * F.linear(F.linear(y, self.a), self.b)

    def delta(self) -> torch.Tensor:
        """What to add to base.weight to get the same result without the extra layers."""
        return self.scale * self.b @ self.a


class Lora(nn.Module):
    """Wraps the encoder's linear layers in place and owns the new parameters."""

    def __init__(self, encoder: nn.Module, rank: int = 8, scale: float = 2.0, dropout: float = 0.05):
        super().__init__()
        self.layers = nn.ModuleDict()
        for i, block in enumerate(encoder.blocks):
            for name in LORA_LAYERS:
                lin = LoraLinear(getattr(block, name), rank, scale, dropout)
                setattr(block, name, lin)
                self.layers[f"{i}_{name}"] = lin

    def trainable(self) -> dict[str, nn.Parameter]:
        return {f"{k}.{p}": getattr(m, p) for k, m in self.layers.items() for p in ("a", "b")}

    def deltas(self) -> dict[tuple[int, str], torch.Tensor]:
        return {(int(k.split("_")[0]), k.split("_")[1]): m.delta().detach() for k, m in self.layers.items()}
