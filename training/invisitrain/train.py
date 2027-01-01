"""Training loop for both adapters, with the paper's three losses.

    L = w_feat * L_feat + w_cos * L_cos + w_ce * L_CE        (Section 4.3, Equations 1 to 3)

L_CE needs only a silent take and its text. L_feat and L_cos pull the silent take's average features towards
those of the same prompt spoken aloud, so they apply only to prompts that also have a "voiced" take.

Differences from the paper, which leaves these open: averages cover the recording but not the silent tail
added for Whisper, and L_feat is a mean over feature dimensions, not a sum, so it does not drown L_CE.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from invisirx import dataset as dsm
from invisirx.transcribe import model_files

from . import export, torchwhisper as tw
from .adapters import Lora, Mapper
from .data import Item, by_prompt, load_items
from .tokenizer import Tokenizer

# The receiver adds 8 s of silence after each recording. Training on 2 s of it is about three times
# faster. The dev score, which picks the epoch, always uses the full 8 s, as in real use.
TRAIN_TAIL_FRAMES = 100


@dataclass
class Config:
    method: str = "lora"                 # "mapper" (the paper's) or "lora"
    base: str = "base.en"
    modes: tuple[str, ...] = ("silent",)
    epochs: int = 0                      # 0 = the method's default
    batch: int = 8
    lr: float = 0.0                      # 0 = the method's default
    weight_decay: float = 0.01
    clip: float = 1.0
    patience: int = 0                    # stop after this many epochs without a better dev loss; 0 = default
    w_feat: float = 1.0
    w_cos: float = 1.0
    w_ce: float = 1.0
    rank: int = 8
    seed: int = 0
    max_prompts: int | None = None       # use only this many training prompts (learning curves)
    include_simulated: bool = False
    decay: bool | None = None            # lower the rate to zero along a half cosine; None = the method's default
    augment: bool = False                # hide random time and frequency bands while training (lora only)

    def __post_init__(self):
        if self.method not in ("mapper", "lora"):
            raise ValueError(f"unknown method {self.method!r}")
        self.epochs = self.epochs or {"mapper": 20, "lora": 4}[self.method]
        self.lr = self.lr or {"mapper": 1e-3, "lora": 5e-4}[self.method]
        self.decay = self.method == "lora" if self.decay is None else self.decay
        self.patience = self.patience or {"mapper": 4, "lora": 2}[self.method]


def half_precision() -> bool:
    """Processors with AMX matrix units train about 1.6 times faster in bfloat16. Others are slower with it."""
    return bool(getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)())


def pooled(h: torch.Tensor, speech: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and variance over time, for the recorded part only."""
    m = (torch.arange(h.shape[1], device=h.device)[None] < speech[:, None]).unsqueeze(-1).to(h.dtype)
    n = m.sum(1)
    mean = (h * m).sum(1) / n
    return mean, (((h - mean[:, None]) ** 2) * m).sum(1) / n


def pad(xs: list[torch.Tensor]) -> torch.Tensor:
    return torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)


def hide_bands(mel: torch.Tensor, speech: torch.Tensor) -> torch.Tensor:
    """SpecAugment: blank two frequency bands (up to 12 of 80) and two moments (up to 0.2 s) of every take."""
    mel = mel.clone()
    for x, n in zip(mel, speech.tolist()):
        low = x.min()
        for _ in range(2):
            w, at = int(torch.randint(0, 13, ())), int(torch.randint(0, x.shape[0] - 12, ()))
            x[at:at + w] = low
            w, at = int(torch.randint(0, 21, ())), int(torch.randint(0, 2 * n, ()))
            x[:, at:at + w] = low
    return mel


class Trainer:
    def __init__(self, cfg: Config, models_dir: Path, say=print):
        torch.manual_seed(cfg.seed)
        self.cfg, self.models_dir, self.say = cfg, Path(models_dir), say
        enc, dec, tok = model_files(cfg.base, self.models_dir, int8=False)
        self.tok = Tokenizer(tok)
        self.w = tw.load(enc, dec, with_encoder=cfg.method == "lora")
        self.mapper = Mapper(self.w.dims.state) if cfg.method == "mapper" else None
        self.lora = Lora(self.w.encoder, cfg.rank) if cfg.method == "lora" else None
        self.params = dict(self.mapper.named_parameters()) if self.mapper else self.lora.trainable()
        self._frozen = None
        self.half = half_precision()

    # ---- frozen features ----
    def frozen_features(self, it: Item) -> torch.Tensor:
        """The deployed (int8) encoder's output, so the mapper trains on what it will see in use."""
        if self._frozen is None:
            import onnxruntime as ort
            enc = model_files(self.cfg.base, self.models_dir, int8=True)[0]
            self._frozen = ort.InferenceSession(export.with_features_output(enc), providers=["CPUExecutionProvider"])
        return torch.from_numpy(self._frozen.run([self._frozen.get_outputs()[-1].name], {"mel": it.mel[None]})[0][0])

    def adapted(self, items: list[Item], short: bool) -> tuple[torch.Tensor, torch.Tensor]:
        n = [min(it.frames, it.speech + TRAIN_TAIL_FRAMES) if short else it.frames for it in items]
        frames = torch.tensor(n)
        if self.mapper is not None:
            return self.mapper(pad([self._cache[it.take_id][:k] for it, k in zip(items, n)])), frames
        mel = pad([torch.from_numpy(it.mel[:, :2 * k].T) for it, k in zip(items, n)]).transpose(1, 2)
        if self.cfg.augment and self.lora.training:
            mel = hide_bands(mel, torch.tensor([it.speech for it in items]))
        return self.w.encoder(mel, frames), frames

    # ---- losses ----
    def losses(self, items: list[Item], short: bool = True) -> dict[str, torch.Tensor]:
        h, frames = self.adapted(items, short)
        out = {"ce": tw.token_loss(self.w, h, frames, [it.tokens for it in items])}
        pairs = [i for i, it in enumerate(items) if it.prompt_id in self.teacher]
        if pairs and (self.cfg.w_feat or self.cfg.w_cos):
            mean, var = pooled(h[pairs], torch.tensor([items[i].speech for i in pairs]))
            t_mean, t_var = (torch.stack([self.teacher[items[i].prompt_id][k] for i in pairs]) for k in (0, 1))
            out["feat"] = ((mean - t_mean) ** 2).mean() + ((var - t_var) ** 2).mean()
            out["cos"] = 1 - F.cosine_similarity(mean, t_mean).mean()
        return out

    def total(self, parts: dict[str, torch.Tensor]) -> torch.Tensor:
        return sum(getattr(self.cfg, f"w_{k}") * v for k, v in parts.items())

    def _modules(self, training: bool) -> None:
        for m in (self.mapper, self.lora):
            if m is not None:
                m.train(training)

    def dev_loss(self, dev: list[Item]) -> float:
        self._modules(False)
        total = n = 0.0
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=self.half):
            for i in range(0, len(dev), self.cfg.batch):
                b = dev[i:i + self.cfg.batch]
                k = sum(len(it.tokens) + 1 for it in b)
                total += self.losses(b, short=False)["ce"].item() * k
                n += k
        return total / n

    # ---- main loop ----
    def fit(self, root: Path) -> dict:
        c, t0 = self.cfg, time.time()
        sim = c.include_simulated
        train = load_items(root, "train", c.modes, self.tok, sim, c.max_prompts)
        dev = load_items(root, "dev", c.modes, self.tok, sim)
        if not train or not dev:
            raise ValueError(f"need accepted takes in both the train and dev splits (modes {c.modes}): "
                             f"found {len(train)} and {len(dev)}. Record more prompts first."
                             + ("" if sim else " Simulated takes are ignored unless --include-simulated is given."))
        used = {it.prompt_id for it in train}
        voiced = [it for it in load_items(root, "train", ("voiced",), self.tok, sim) if it.prompt_id in used]
        self._cache = {it.take_id: self.frozen_features(it) for it in train + dev} if self.mapper else {}
        self.teacher = {}
        for pid, idx in by_prompt(voiced).items():
            stats = [pooled(self.frozen_features(voiced[i])[None], torch.tensor([voiced[i].speech])) for i in idx]
            self.teacher[pid] = tuple(torch.stack([s[k][0] for s in stats]).mean(0) for k in (0, 1))
        self.say(f"{c.method} on {c.base}: {len(train)} takes of {len(used)} prompts to train, {len(dev)} dev takes, "
                 f"{len(self.teacher)} prompts with a voiced pair, "
                 f"{sum(p.numel() for p in self.params.values()):,} trainable numbers, {time.time() - t0:.0f} s to load")
        opt = torch.optim.AdamW(self.params.values(), lr=c.lr, weight_decay=c.weight_decay)
        rng = np.random.default_rng(c.seed)
        # The untrained adapter (plain Whisper) is candidate 0, so a harmful adapter is never kept.
        best = first = self.dev_loss(dev)
        state, best_epoch, history = copy.deepcopy(self._state()), 0, [{"epoch": 0, "dev_ce": first}]
        self.say(f"epoch  0  dev {first:.3f} (plain Whisper)")
        for epoch in range(1, c.epochs + 1):
            self._modules(True)
            sums: dict[str, list[float]] = {}
            # Similar lengths share a batch (less padding); the order of batches is random.
            order = sorted(rng.permutation(len(train)), key=lambda i: train[i].speech // 25)
            batches = [order[i:i + c.batch] for i in range(0, len(order), c.batch)]
            for step, b in enumerate(rng.permutation(len(batches))):
                if c.decay:
                    done = (epoch - 1 + step / len(batches)) / c.epochs
                    opt.param_groups[0]["lr"] = c.lr * 0.5 * (1 + np.cos(np.pi * done)) * min(1, done * 20 + 0.1)
                with torch.autocast("cpu", torch.bfloat16, enabled=self.half):
                    parts = self.losses([train[i] for i in batches[b]])
                loss = self.total(parts)
                opt.zero_grad()
                loss.backward()
                if not torch.isfinite(torch.nn.utils.clip_grad_norm_(self.params.values(), c.clip)):
                    raise FloatingPointError("training diverged; try a lower --lr")
                opt.step()
                for k, v in parts.items():
                    sums.setdefault(k, []).append(v.item())
            d = self.dev_loss(dev)
            history.append({"epoch": epoch, "dev_ce": d, **{f"train_{k}": float(np.mean(v)) for k, v in sums.items()}})
            self.say(f"epoch {epoch:2d}  dev {d:.3f}  train " + " ".join(f"{k} {np.mean(v):.3f}" for k, v in sums.items())
                     + f"  {time.time() - t0:.0f} s")
            if d < best:
                best, best_epoch, state = d, epoch, copy.deepcopy(self._state())
            elif epoch - best_epoch >= c.patience:
                break
        self._restore(state)
        self._modules(False)
        return {"config": asdict(c), "best_epoch": best_epoch, "dev_ce_before": first, "dev_ce_after": best,
                "history": history, "train_takes": [it.take_id for it in train], "train_prompts": len(used),
                "voiced_pairs": len(self.teacher), "seconds": round(time.time() - t0),
                "bfloat16": self.half,
                "manifest_sha256": dsm.hashlib.sha256(dsm.load(root).manifest.read_bytes()).hexdigest()}

    def _state(self) -> dict[str, torch.Tensor]:
        return {k: p.detach() for k, p in self.params.items()}

    def _restore(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, p in self.params.items():
                p.copy_(state[k])

    def save(self, name: str, info: dict) -> Path:
        return export.write_model(self.cfg.base, name, self.models_dir, info, self.mapper,
                                  self.lora.deltas() if self.lora else None)
