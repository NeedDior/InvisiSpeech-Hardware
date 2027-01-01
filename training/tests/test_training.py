"""Adapters, export into the receiver's format, data rules and the comparison. Runs on noise, so no voice model."""

import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from conftest import MODEL
from invisirx import dataset as dsm
from invisirx.session import write_wav
from invisirx.transcribe import DEFAULT_MODELS
from invisirx.whisper_scored import ScoredWhisper
from invisitrain import compare, export, torchwhisper as tw
from invisitrain.__main__ import main
from invisitrain.adapters import Lora, Mapper
from invisitrain.data import load_items
from invisitrain.tokenizer import Tokenizer
from invisitrain.train import Config, Trainer, pooled


def run(model: onnx.ModelProto, mel):
    s = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return s.run(None, {"mel": mel})


@pytest.fixture(scope="module")
def mel():
    return np.random.default_rng(1).normal(0, 0.5, (1, 80, 300)).astype(np.float32)


@pytest.fixture
def models(files, tmp_path):
    """A private models folder, so tests never write next to the real ones."""
    d = tmp_path / "models"
    d.mkdir()
    (d / files[0].parent.name).symlink_to(files[0].parent)
    return d


def dataset(root, prompts=40, simulated=False):
    rng = np.random.default_rng(0)
    for i in range(prompts):
        for mode in ("silent", "voiced"):
            tid = f"{mode}{i:02d}"
            (root / "takes").mkdir(parents=True, exist_ok=True)
            write_wav(root / "takes" / f"{tid}.wav", (rng.normal(0, 2000, 6000)).astype(np.int16))
            dsm.append(root, {"event": "take", "take_id": tid, "session": "s", "prompt_id": f"p:{i}", "set": "t",
                              "kind": "question", "group": None, "text": f"What is {i} plus one?", "mode": mode,
                              "wav": f"takes/{tid}.wav", "duration_s": 0.75, "status": "accepted",
                              "simulated": simulated})
    return root


def test_mapper_in_onnx_equals_torch(files, mel):
    torch.manual_seed(0)
    plain = onnx.load(str(files[0]))
    w = tw.load(files[0], files[1], with_encoder=True)
    mapper = Mapper(w.dims.state).eval()
    same = onnx.load(str(files[0]))
    export.insert_mapper(same, mapper)
    for a, b in zip(run(plain, mel), run(same, mel)):
        np.testing.assert_allclose(a, b, atol=1e-5)          # untrained = plain Whisper
    torch.nn.init.normal_(mapper.fc2.weight, std=0.05)
    changed = onnx.load(str(files[0]))
    export.insert_mapper(changed, mapper)
    onnx.checker.check_model(changed)
    k = run(changed, mel)[0]
    with torch.no_grad():
        want = w.decoder.blocks[0].xkey(mapper(w.encoder(torch.from_numpy(mel))))
    assert np.abs(k[0] - run(plain, mel)[0][0]).max() > 0.1
    np.testing.assert_allclose(k[0], want.numpy(), atol=5e-3)


def test_merged_lora_equals_torch(files, mel):
    torch.manual_seed(0)
    w = tw.load(files[0], files[1], with_encoder=True)
    lora = Lora(w.encoder, rank=4).eval()
    for layer in lora.layers.values():
        torch.nn.init.normal_(layer.b, std=0.02)
    m = onnx.load(str(files[0]))
    export.merge_lora(m, lora.deltas())
    with torch.no_grad():
        want = w.decoder.blocks[0].xvalue(w.encoder(torch.from_numpy(mel)))
    got = run(m, mel)[1][0]
    assert np.abs(got - run(onnx.load(str(files[0])), mel)[1][0]).max() > 0.1
    np.testing.assert_allclose(got, want.numpy(), atol=5e-3)


def test_pooled_ignores_the_silent_tail():
    h = torch.randn(1, 10, 4)
    mean, var = pooled(torch.cat([h, 99 * torch.ones(1, 5, 4)], 1), torch.tensor([10]))
    torch.testing.assert_close(mean, h.mean(1))
    torch.testing.assert_close(var, h.var(1, unbiased=False))


def test_test_prompts_and_simulated_takes_stay_out(files, tmp_path):
    tok = Tokenizer(files[2])
    root = dataset(tmp_path / "real")
    parts = {s: {i.prompt_id for i in load_items(root, s, ("silent", "voiced"), tok)} for s in dsm.SPLITS}
    assert all(parts.values()) and sum(map(len, parts.values())) == 40
    assert not parts["train"] & parts["test"] and not parts["train"] & parts["dev"]
    few = {i.prompt_id for i in load_items(root, "train", ("silent",), tok, max_prompts=5)}
    assert len(few) == 5 and few < parts["train"]
    sim = dataset(tmp_path / "sim", simulated=True)
    assert load_items(sim, "train", ("silent",), tok) == []
    with pytest.raises(ValueError, match="include-simulated"):
        Trainer(Config(method="mapper"), DEFAULT_MODELS, say=lambda _: None).fit(sim)


@pytest.mark.parametrize("method", ["mapper", "lora"])
def test_train_then_use_in_the_receiver(method, models, tmp_path, capsys):
    """The takes are noise, so all there is to learn is the wording. The receiver must load the result."""
    root, name = dataset(tmp_path / "data"), f"t-{MODEL}"
    args = ["train", "--name", name, "--method", method, "--epochs", "1", "--data", str(root), "--models", str(models)]
    assert main([*args, "--max-prompts", "12"]) == 0
    info = json.loads((models / f"sherpa-onnx-whisper-{name}" / "training.json").read_text())
    assert info["best_epoch"] == 1 and info["dev_ce_after"] < info["dev_ce_before"] and info["voiced_pairs"] == 12
    noise = np.random.default_rng(3).normal(0, 2000, 6000).astype(np.int16)
    plain, new = (ScoredWhisper(m, models).transcribe_scored(noise) for m in (MODEL, name))
    assert (plain.text, plain.confidence) != (new.text, new.confidence)
    assert main(["compare", "--name", name, "--data", str(root), "--models", str(models)]) == 0
    assert "wrong words" in capsys.readouterr().out
    assert main(args) == 2                                    # never overwrites a model


def test_stock_model_names_are_refused(models):
    with pytest.raises(ValueError):
        export.write_model(MODEL, MODEL, models, {})


def test_verdict_needs_a_clear_difference():
    ref = "one two three four"
    rows = lambda hyps: [{"take_id": str(i), "ref": f"{ref} {'abcdefghij'[i % 10] * (i + 1)}", "hyp": h}  # noqa: E731
                         for i, h in enumerate(hyps)]
    bad, good = rows(["one"] * 20), rows([ref] * 20)
    assert compare.verdict(compare.summarise(bad, good)).startswith("Better")
    assert compare.verdict(compare.summarise(good, bad)).startswith("Worse")
    assert compare.verdict(compare.summarise(good, rows([ref] * 19 + ["one two three"]))).startswith("No clear")
    with pytest.raises(ValueError):
        compare.summarise(bad, good[:-1])


def test_hiding_bands_changes_some_of_a_copy():
    from invisitrain.train import hide_bands
    torch.manual_seed(0)
    mel = torch.rand(2, 80, 400)
    before = mel.clone()
    out = hide_bands(mel, torch.tensor([50, 60]))
    assert torch.equal(mel, before) and not torch.equal(out, mel)
    assert (out == mel).float().mean() > 0.6
