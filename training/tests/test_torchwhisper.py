"""The PyTorch copy must compute what the deployed ONNX files compute."""

import numpy as np
import onnxruntime as ort
import pytest
import torch
from invisitrain import torchwhisper as tw
from invisitrain.tokenizer import Tokenizer


@pytest.fixture(scope="module")
def whisper(files):
    return tw.load(files[0], files[1], with_encoder=True)


def test_encoder_and_decoder_match_onnxruntime(files, whisper):
    mel = np.random.default_rng(0).normal(0, 0.5, (1, 80, 600)).astype(np.float32)
    enc = ort.InferenceSession(str(files[0]), providers=["CPUExecutionProvider"])
    k, v = enc.run(None, {"mel": mel})
    with torch.no_grad():
        h = whisper.encoder(torch.from_numpy(mel))
        for i, b in enumerate(whisper.decoder.blocks):
            np.testing.assert_allclose(b.xkey(h).numpy(), k[i], atol=2e-3)
            np.testing.assert_allclose(b.xvalue(h).numpy(), v[i], atol=2e-3)
        tokens = np.array([[*whisper.dims.prompt, 1867, 318, 1105]])
        y = whisper.decoder(torch.from_numpy(tokens), h, torch.tensor([h.shape[1]])) @ whisper.decoder.embed.T
    dec = ort.InferenceSession(str(files[1]), providers=["CPUExecutionProvider"])
    cache = np.zeros((whisper.dims.text_layer, 1, 448, whisper.dims.state), np.float32)
    names = [i.name for i in dec.get_inputs()]
    logits = dec.run(None, dict(zip(names, [tokens, cache, cache, k, v, np.array([0])])))[0]
    np.testing.assert_allclose(y.numpy(), logits, atol=2e-2)


def test_padding_a_batch_changes_nothing(whisper):
    torch.manual_seed(0)
    h = torch.randn(2, 60, whisper.dims.state)
    t = [[1867, 318], [1867, 318, 262, 4238]]
    with torch.no_grad():
        both = whisper.decoder(torch.tensor([[50257, 50362, 1867]] * 2), h, torch.tensor([40, 60]))
        one = whisper.decoder(torch.tensor([[50257, 50362, 1867]]), h[:1, :40], torch.tensor([40]))
        np.testing.assert_allclose(both[0].numpy(), one[0].numpy(), atol=1e-4)
        joint = tw.token_loss(whisper, h, torch.tensor([60, 60]), t)
        a, b = (tw.token_loss(whisper, h[i:i + 1], torch.tensor([60]), [t[i]]) for i in range(2))
    assert joint.item() == pytest.approx((3 * a.item() + 5 * b.item()) / 8, abs=1e-4)


def test_tokenizer_round_trip_and_known_ids(files):
    tok = Tokenizer(files[2])
    for text in ("What is 12 times 7?", "It's the dog's 3.5 km/h, isn't it?", "caf\u00e9 na\u00efve"):
        assert tok.decode(tok.encode(text)) == text
    assert tok.encode("Hello world") == [18435, 995]      # GPT-2: " Hello", " world"
    assert len(tok.encode("multiplication")) <= 2         # merged into long pieces, not bytes
