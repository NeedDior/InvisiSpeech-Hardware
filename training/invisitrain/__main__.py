"""python -m invisitrain train | compare | simulate"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from invisirx.transcribe import DEFAULT_MODELS

from . import ROOT

DATASET = ROOT / "receiver" / "recordings" / "dataset"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="invisitrain", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train on your recordings and write a new model for the receiver")
    t.add_argument("--name", required=True, help="name of the new model, for example mine-base.en")
    t.add_argument("--base", default="base.en", help="base.en, small.en or tiny.en")
    t.add_argument("--method", choices=("lora", "mapper"), default="lora", help="mapper = the paper's method")
    t.add_argument("--epochs", type=int, default=0)
    t.add_argument("--lr", type=float, default=0.0, help="learning rate (default: the method's own)")
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-prompts", type=int, help="use only this many prompts, to see how much data matters")
    t.add_argument("--no-voiced", action="store_true", help="ignore takes spoken aloud (text loss only)")
    t.add_argument("--decay", action=argparse.BooleanOptionalAction, default=None,
                   help="lower the learning rate towards zero during training (default: on for lora)")
    t.add_argument("--augment", action="store_true", help="hide random parts of each take while training")
    c = sub.add_parser("compare", help="score a trained model against the plain one on unseen prompts")
    c.add_argument("--name", required=True)
    c.add_argument("--base", help="plain model to compare with (default: the one it was trained from)")
    c.add_argument("--split", default="test", choices=("test", "dev", "train", "all"))
    c.add_argument("--report", help="write every transcript to this JSON file")
    for s in (t, c):
        s.add_argument("--data", default=str(DATASET), help="dataset folder made by `invisirx collect`")
        s.add_argument("--modes", default="silent", help="comma-separated: silent, whisper, voiced")
        s.add_argument("--models", default=str(DEFAULT_MODELS))
        s.add_argument("--include-simulated", action="store_true")
    m = sub.add_parser("simulate", help="make a synthetic dataset, to try the tools without a sensor")
    m.add_argument("--out", required=True)
    m.add_argument("--voice", type=int, default=100, help="0 to 903")
    m.add_argument("--takes", type=int, default=2, help="silent takes per prompt")
    m.add_argument("--unseen", action="store_true", help="the assistant's test questions instead of the prompt sets")
    m.add_argument("--limit", type=int)
    a = p.parse_args(argv)
    try:
        return {"train": _train, "compare": _compare, "simulate": _simulate}[a.cmd](a)
    except (ValueError, FileNotFoundError, FileExistsError, FloatingPointError) as e:
        print(f"invisitrain: {e}", file=sys.stderr)
        return 2


def _train(a) -> int:
    from .train import Config, Trainer
    if (Path(a.models) / f"sherpa-onnx-whisper-{a.name}").exists():
        raise FileExistsError(f"model {a.name} exists already; pick another --name")
    tr = Trainer(Config(method=a.method, base=a.base, modes=tuple(a.modes.split(",")), epochs=a.epochs, lr=a.lr,
                        batch=a.batch, seed=a.seed, augment=a.augment, decay=a.decay, max_prompts=a.max_prompts,
                        include_simulated=a.include_simulated,
                        **({"w_feat": 0.0, "w_cos": 0.0} if a.no_voiced else {})),
                 Path(a.models), say=lambda s: print(s, flush=True))
    info = tr.fit(Path(a.data))
    if info["best_epoch"] == 0:
        print("Training never beat plain Whisper on the dev prompts, so no model was written. Record more prompts.")
        return 1
    print(f"Wrote {tr.save(a.name, info)}\nNow check it on unseen prompts: python -m invisitrain compare --name {a.name}")
    return 0


def _compare(a) -> int:
    from . import compare as cmp
    models = Path(a.models)
    base = a.base or json.loads((models / f"sherpa-onnx-whisper-{a.name}" / "training.json").read_text())["base_model"]
    rows = [cmp.transcribe_split(Path(a.data), m, models, None if a.split == "all" else a.split,
                                 tuple(a.modes.split(",")), a.include_simulated) for m in (base, a.name)]
    s = cmp.summarise(*rows)
    print(cmp.show(s))
    sets = sorted({r["set"] for r in rows[0]})
    for name in sets if len(sets) > 1 else []:
        one = cmp.summarise(*([r for r in part if r["set"] == name] for part in rows))
        print(f"  {name:10} {one['takes']:4d} takes   {100 * one['wer_before']:5.1f}% -> {100 * one['wer_after']:5.1f}%")
    if a.report:
        Path(a.report).write_text(json.dumps({"base": base, "name": a.name, "summary": s, "before": rows[0],
                                              "after": rows[1]}, indent=1), encoding="utf-8")
    return 0


def _simulate(a) -> int:
    from . import simulate as sim
    items = (sim.extra_questions() if a.unseen else sim.prompts())[:a.limit]
    print(f"{sim.make(Path(a.out), a.voice, items, a.takes)} simulated takes in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
