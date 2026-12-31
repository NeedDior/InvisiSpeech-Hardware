"""Writes a trained adapter back into the ONNX files, as a complete model folder.

The result is a normal model for the receiver: `--model NAME` works in every invisirx command, with
no new code or packages on the laptop side. The decoder is not changed, so it is linked, not copied.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
from invisirx.transcribe import model_files, sha256_files
from onnx import TensorProto, helper, numpy_helper

from .adapters import Mapper
from .torchwhisper import weight_names

_ONNX_LAYER = {"query": "attn/query", "key": "attn/key", "value": "attn/value", "out": "attn/out",
               "fc1": "mlp/mlp.0", "fc2": "mlp/mlp.2"}


def features_tensor(graph: onnx.GraphProto) -> str:
    """Name of the encoder's final output (the input of every cross-attention key/value layer)."""
    by_name = {n.name: n for n in graph.node}
    if "/key/MatMul" in by_name:
        return by_name["/key/MatMul"].input[0]
    quantized = by_name["/key/MatMul_quant"].input[0]
    return next(n.input[0] for n in graph.node if quantized in n.output)


def with_features_output(encoder: Path) -> bytes:
    """The encoder with its final output exposed as a third output."""
    m = onnx.load(str(encoder))
    m.graph.output.append(helper.make_tensor_value_info(features_tensor(m.graph), TensorProto.FLOAT, None))
    return m.SerializeToString()


def insert_mapper(model: onnx.ModelProto, mapper: Mapper) -> None:
    g, h = model.graph, features_tensor(model.graph)
    pre = "invisitrain_mapper_"
    c = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in {
        "ln_w": mapper.ln.weight, "ln_b": mapper.ln.bias, "w1": mapper.fc1.weight.T, "b1": mapper.fc1.bias,
        "w2": mapper.fc2.weight.T, "b2": mapper.fc2.bias, "alpha": mapper.alpha}.items()}
    c |= {"eps": np.float32(mapper.ln.eps), "sqrt2": np.float32(2 ** 0.5), "one": np.float32(1),
          "half": np.float32(0.5)}
    g.initializer.extend(numpy_helper.from_array(np.asarray(v), pre + k) for k, v in c.items())
    nodes = []

    def op(kind: str, out: str, *ins: str, **attrs) -> str:
        names = [i if i == h else pre + i for i in ins]
        nodes.append(helper.make_node(kind, names, [pre + out], name=f"/{pre}{out}", **attrs))
        return out
    op("ReduceMean", "mean", h, axes=[-1])
    op("Sub", "centred", h, "mean")
    op("Mul", "square", "centred", "centred")
    op("ReduceMean", "var", "square", axes=[-1])
    op("Add", "var_eps", "var", "eps")
    op("Sqrt", "std", "var_eps")
    op("Div", "normed", "centred", "std")
    op("Mul", "ln1", "normed", "ln_w")
    op("Add", "ln2", "ln1", "ln_b")
    op("MatMul", "m1", "ln2", "w1")
    op("Add", "z", "m1", "b1")
    op("Div", "g1", "z", "sqrt2")
    op("Erf", "g2", "g1")
    op("Add", "g3", "g2", "one")
    op("Mul", "g4", "z", "g3")
    op("Mul", "gelu", "g4", "half")
    op("MatMul", "m2", "gelu", "w2")
    op("Add", "f", "m2", "b2")
    op("Mul", "scaled", "f", "alpha")
    op("Add", "out", h, "scaled")
    at = next(i for i, n in enumerate(g.node) if h in n.output) + 1
    for n in g.node[at:]:
        for i, name in enumerate(n.input):
            if name == h:
                n.input[i] = pre + "out"
    old = list(g.node)
    del g.node[:]
    g.node.extend(old[:at] + nodes + old[at:])


def merge_lora(model: onnx.ModelProto, deltas: dict[tuple[int, str], torch.Tensor]) -> None:
    nodes = weight_names(model.graph)
    stored = {i.name: i for i in model.graph.initializer}
    for (block, layer), d in deltas.items():
        name = nodes[f"/audioEncoder/blocks.{block}/{_ONNX_LAYER[layer]}/MatMul"][0]
        w = numpy_helper.to_array(stored[name])
        stored[name].CopyFrom(numpy_helper.from_array((w + d.cpu().numpy().T).astype(w.dtype), name))


def write_model(base: str, name: str, models_dir: Path, info: dict, mapper: Mapper | None = None,
                deltas: dict | None = None) -> Path:
    """Create models_dir/sherpa-onnx-whisper-NAME. The folder appears only once it is complete."""
    if not name.endswith(".en") or name in ("tiny.en", "base.en", "small.en", "medium.en"):
        raise ValueError(f"model name must end in .en and not be a stock Whisper name, got {name!r}")
    out = Path(models_dir) / f"sherpa-onnx-whisper-{name}"
    if out.exists():
        raise FileExistsError(f"{out} exists; pick another --name (models are never overwritten)")
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for int8 in (False, True):
        enc, dec, tok = model_files(base, models_dir, int8)
        suf = ".int8.onnx" if int8 else ".onnx"
        target = tmp / f"{name}-encoder{suf}"
        if mapper is not None:
            m = onnx.load(str(enc))
            insert_mapper(m, mapper)
            onnx.save(m, str(target))
        elif not int8:
            m = onnx.load(str(enc))
            merge_lora(m, deltas or {})
            onnx.save(m, str(target))
        else:                                    # quantize the changed weights the way the stock files were
            import logging

            from onnxruntime.quantization import QuantType, quantize_dynamic
            logging.getLogger().addFilter(lambda r: "pre-processing before quantization" not in r.getMessage())
            quantize_dynamic(str(tmp / f"{name}-encoder.onnx"), str(target), op_types_to_quantize=["MatMul"],
                             weight_type=QuantType.QInt8)
        for src, dst in ((dec, f"{name}-decoder{suf}"), (tok, f"{name}-tokens.txt")):
            if not (tmp / dst).exists():
                try:
                    os.link(src, tmp / dst)
                except OSError:
                    shutil.copyfile(src, tmp / dst)
    info = {**info, "base_model": base, "base_sha256": sha256_files(model_files(base, models_dir))}
    (tmp / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    tmp.rename(out)
    return out
