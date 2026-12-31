"""Whisper in PyTorch, loaded from the same ONNX files the receiver runs.

Reading the weights from those files means training needs no other download, and what is
trained is exactly what is deployed. Only what training needs is here: the encoder, and the
decoder with teacher forcing. tests/test_torchwhisper.py checks both against onnxruntime.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from torch import nn


@dataclass(frozen=True)
class Dims:
    n_mels: int
    state: int
    audio_head: int
    audio_layer: int
    text_head: int
    text_layer: int
    prompt: tuple[int, ...]     # start-of-transcript sequence plus "no timestamps"
    eot: int


def read_dims(encoder: onnx.ModelProto) -> Dims:
    m = {p.key: p.value for p in encoder.metadata_props}
    return Dims(int(m["n_mels"]), int(m["n_audio_state"]), int(m["n_audio_head"]), int(m["n_audio_layer"]),
                int(m["n_text_head"]), int(m["n_text_layer"]),
                (*(int(t) for t in m["sot_sequence"].split(",")), int(m["no_timestamps"])), int(m["eot"]))


def weight_names(graph: onnx.GraphProto) -> dict[str, list[str]]:
    """Node name -> the stored weights it reads. The export kept node names but not all weight names."""
    stored = {i.name for i in graph.initializer}
    return {n.name: [x for x in n.input if x in stored] for n in graph.node if any(x in stored for x in n.input)}


class _Weights:
    def __init__(self, model: onnx.ModelProto):
        self.by_name = {i.name: i for i in model.graph.initializer}
        self.nodes = weight_names(model.graph)

    def raw(self, name: str) -> torch.Tensor:
        return torch.from_numpy(np.array(numpy_helper.to_array(self.by_name[name]), np.float32))

    def of(self, node: str, i: int = 0) -> torch.Tensor:
        return self.raw(self.nodes[node][i])

    def linear(self, node: str, suffix: str = "") -> nn.Linear:
        w = self.of(f"{node}/MatMul") if not suffix else self.of(f"{node}{suffix}/MatMul")
        add = f"{node}{suffix}/Add"
        lin = nn.Linear(w.shape[0], w.shape[1], bias=add in self.nodes)
        lin.weight.data = w.T.contiguous()
        if add in self.nodes:
            lin.bias.data = self.of(add)
        return lin

    def norm(self, prefix: str) -> nn.LayerNorm:
        w = self.raw(f"{prefix}.weight")
        ln = nn.LayerNorm(w.shape[0], eps=1e-5)
        ln.weight.data, ln.bias.data = w, self.raw(f"{prefix}.bias")
        return ln


def _heads(x: torch.Tensor, n: int) -> torch.Tensor:
    return x.unflatten(-1, (n, -1)).transpose(1, 2)


def _attend(q, k, v, n: int, **kw) -> torch.Tensor:
    y = F.scaled_dot_product_attention(_heads(q, n), _heads(k, n), _heads(v, n), **kw)
    return y.transpose(1, 2).flatten(2)


class EncoderBlock(nn.Module):
    def __init__(self, w: _Weights, i: int, heads: int):
        super().__init__()
        p, self.heads = f"/audioEncoder/blocks.{i}", heads
        self.attn_ln = w.norm(f"audioEncoder.blocks.{i}.attn_ln")
        self.mlp_ln = w.norm(f"audioEncoder.blocks.{i}.mlp_ln")
        self.query, self.key = w.linear(f"{p}/attn/query"), w.linear(f"{p}/attn/key")
        self.value, self.out = w.linear(f"{p}/attn/value"), w.linear(f"{p}/attn/out")
        self.fc1, self.fc2 = w.linear(f"{p}/mlp/mlp.0"), w.linear(f"{p}/mlp/mlp.2")

    def forward(self, x, mask=None):
        z = self.attn_ln(x)
        x = x + self.out(_attend(self.query(z), self.key(z), self.value(z), self.heads, attn_mask=mask))
        return x + self.fc2(F.gelu(self.fc1(self.mlp_ln(x))))


class Encoder(nn.Module):
    def __init__(self, model: onnx.ModelProto, d: Dims):
        super().__init__()
        w = _Weights(model)
        self.conv1 = nn.Conv1d(d.n_mels, d.state, 3, padding=1)
        self.conv2 = nn.Conv1d(d.state, d.state, 3, stride=2, padding=1)
        for conv, node in ((self.conv1, "/audioEncoder/conv1/Conv"), (self.conv2, "/audioEncoder/conv2/Conv")):
            conv.weight.data, conv.bias.data = w.of(node, 0), w.of(node, 1)
        self.register_buffer("position", w.raw("audioEncoder.positional_embedding"))
        self.blocks = nn.ModuleList(EncoderBlock(w, i, d.audio_head) for i in range(d.audio_layer))
        self.ln_post = w.norm("audioEncoder.ln_post")

    def forward(self, mel: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
        """(batch, 80, 2T) -> (batch, T, state). `frames` = real length of each item when padded."""
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        x = x + self.position[:x.shape[1]]
        mask = None if frames is None else length_mask(frames, x.shape[1])
        for b in self.blocks:
            x = b(x, mask)
        return self.ln_post(x)


def length_mask(frames: torch.Tensor, n: int) -> torch.Tensor:
    return (torch.arange(n, device=frames.device)[None] < frames[:, None])[:, None, None]


class DecoderBlock(nn.Module):
    def __init__(self, dec: _Weights, enc: _Weights, i: int, heads: int):
        super().__init__()
        s = lambda n: f"_{n}" if n else ""  # noqa: E731   the export numbers repeated modules
        self.heads = heads
        self.attn_ln = dec.norm(f"textDecoder.blocks.{i}.attn_ln")
        self.cross_ln = dec.norm(f"textDecoder.blocks.{i}.cross_attn_ln")
        self.mlp_ln = dec.norm(f"textDecoder.blocks.{i}.mlp_ln")
        self.query, self.out = dec.linear("/query", s(2 * i)), dec.linear("/out", s(2 * i))
        self.key, self.value = dec.linear("/key", s(i)), dec.linear("/value", s(i))
        self.xquery, self.xout = dec.linear("/query", s(2 * i + 1)), dec.linear("/out", s(2 * i + 1))
        # The keys and values made from the audio are computed in the encoder file.
        self.xkey, self.xvalue = enc.linear("/key", s(i)), enc.linear("/value", s(i))
        self.fc1, self.fc2 = dec.linear("/mlp/mlp.0", s(i)), dec.linear("/mlp/mlp.2", s(i))

    def forward(self, x, h, mask):
        z = self.attn_ln(x)
        x = x + self.out(_attend(self.query(z), self.key(z), self.value(z), self.heads, is_causal=True))
        x = x + self.xout(_attend(self.xquery(self.cross_ln(x)), self.xkey(h), self.xvalue(h), self.heads,
                                  attn_mask=mask))
        return x + self.fc2(F.gelu(self.fc1(self.mlp_ln(x))))


class Decoder(nn.Module):
    def __init__(self, decoder: onnx.ModelProto, encoder: onnx.ModelProto, d: Dims):
        super().__init__()
        dec, enc = _Weights(decoder), _Weights(encoder)
        self.embed = nn.Parameter(dec.raw("textDecoder.token_embedding.weight"))
        self.position = nn.Parameter(dec.raw("textDecoder.positional_embedding"))
        self.blocks = nn.ModuleList(DecoderBlock(dec, enc, i, d.text_head) for i in range(d.text_layer))
        self.ln = dec.norm("textDecoder.ln")

    def forward(self, tokens: torch.Tensor, h: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """(batch, L) token ids + (batch, T, state) audio features -> (batch, L, state), before the output layer."""
        x = F.embedding(tokens, self.embed) + self.position[:tokens.shape[1]]
        mask = length_mask(frames, h.shape[1])
        for b in self.blocks:
            x = b(x, h, mask)
        return self.ln(x)


@dataclass
class TorchWhisper:
    dims: Dims
    decoder: Decoder
    encoder: Encoder | None


def load(encoder_onnx: Path, decoder_onnx: Path, with_encoder: bool = False) -> TorchWhisper:
    """Everything is frozen; adapters are added outside."""
    enc = onnx.load(str(encoder_onnx))
    d = read_dims(enc)
    w = TorchWhisper(d, Decoder(onnx.load(str(decoder_onnx)), enc, d), Encoder(enc, d) if with_encoder else None)
    for m in (w.decoder, w.encoder):
        if m is not None:
            m.eval().requires_grad_(False)
    return w


def token_loss(w: TorchWhisper, h: torch.Tensor, frames: torch.Tensor, texts: list[list[int]]) -> torch.Tensor:
    """Mean cross-entropy per token (end-of-text included) of the right transcripts, teacher-forced."""
    p, eot = list(w.dims.prompt), w.dims.eot
    n = len(p) + max(map(len, texts))
    inp = torch.full((len(texts), n), eot)
    out = torch.full((len(texts), n), -100)
    for i, t in enumerate(texts):
        inp[i, :len(p) + len(t)] = torch.tensor(p + t)
        out[i, len(p) - 1:len(p) + len(t)] = torch.tensor(t + [eot])
    y = w.decoder(inp.to(h.device), h, frames)
    keep = out.to(h.device) != -100
    logits = y[keep] @ w.decoder.embed.T       # only the scored positions: the vocabulary is large
    return F.cross_entropy(logits.float(), out.to(h.device)[keep])


__all__ = ["Decoder", "Dims", "Encoder", "TorchWhisper", "length_mask", "load", "read_dims", "token_loss",
           "weight_names"]
