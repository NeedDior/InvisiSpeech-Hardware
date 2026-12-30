"""Collection sessions against the simulated device: keep, redo, discard, skip, reject later,
resume, quality checks, link drops and the security policy. No models needed."""

import asyncio

import numpy as np
import pytest

from conftest import speechlike
from invisirx import dataset as dsm
from invisirx.collect import CollectOptions, CollectSession, ScriptedUI, plan
from invisirx.prompts import Prompt
from invisirx.record import SecurityPolicyError
from invisirx.simdevice import Faults, SimLink, SimulatedDevice

PROMPTS = [Prompt(f"t:{i}", "t", "question", f"Question number {i}?") for i in range(4)]
PASSAGE = [Prompt(f"p:g.{i}", "p", "passage", f"chunk {i} of the passage", "p:g", i, 3) for i in (1, 2, 3)]


class SimUI(ScriptedUI):
    """Answers from a script; the "stop" answer waits until the simulated speaker has finished."""

    def __init__(self, link, answers):
        super().__init__(answers)
        self.link = link

    async def ask(self, prompt):
        if prompt == "":
            self.show("<stop>")
            while self.link._task is not None and not self.link._task.done():
                await asyncio.sleep(0.01)
            return ""
        return await super().ask(prompt)


def make(tmp_path, answers, audio=None, faults=None, security=2, prompts=PROMPTS, **kw):
    dev = SimulatedDevice(audio8k=np.zeros(8, np.int16), speed=40.0, faults=faults or Faults(), security_mode=security)
    link = SimLink(dev)
    loud = audio if audio is not None else speechlike(1.0)

    def before(p):
        n = int(0.3 * 8000)
        dev.audio8k = (np.random.default_rng(1).normal(0, 5, n * 3).astype(np.int16) if p.kind == "rest"
                       else loud)
        dev.cursor = 0
    kw = {"seed": 0, "order": "file", "rest_s": 0.5, "lead_in_s": 0.01, "tail_s": 0.01, "simulated": True, **kw}
    opts = CollectOptions(root=tmp_path / "ds", **kw)
    ui = SimUI(link, answers)
    return CollectSession(link, prompts, opts, ui=ui, before_take=before), ui


def run(s):
    return asyncio.run(s.run())


def test_keep_redo_discard_skip(tmp_path):
    # Answers per take: start, then keep/redo/discard (the stop is the simulated speaker finishing).
    # rest, then: P0 keep | P1 redo then keep | P2 discard | P3 skip
    s, ui = make(tmp_path, ["", "", "", "", "r", "", "", "", "x", "s"])
    res = run(s)
    ds = dsm.load(tmp_path / "ds")
    acc = sorted(t["prompt_id"] for t in ds.accepted())
    assert acc == ["t:0", "t:1"]
    rej = {t["prompt_id"]: t["reasons"] for t in ds.takes.values() if t["status"] == "rejected"}
    assert rej["t:1"] == ["redo: speaker asked for a redo"] and rej["t:2"] == ["discarded: by speaker"]
    assert res["skipped"] == 1
    t0 = next(t for t in ds.accepted() if t["prompt_id"] == "t:0")
    assert t0["text"] == "Question number 0?" and t0["mode"] == "silent" and t0["simulated"]
    assert t0["snr_db"] > 20 and t0["loss_ratio"] == 0 and 0.9 < t0["duration_s"] < 1.5
    assert (tmp_path / "ds" / t0["wav"]).exists()
    assert (tmp_path / "ds" / t0["wav"].replace(".wav", ".packets.bin")).exists()
    rest = [t for t in ds.takes.values() if t["kind"] == "rest"]
    assert len(rest) == 1 and rest[0]["status"] == "accepted"
    sess = list(ds.sessions.values())[0]
    assert sess["security"] == "lesc-passkey" and sess["planned_prompts"] == 4


def test_resume_only_records_whats_missing_and_reject_previous(tmp_path):
    s, _ = make(tmp_path, ["", "", "", "", "", "q"])  # rest, P0 keep, P1 keep, quit
    run(s)
    ds = dsm.load(tmp_path / "ds")
    assert len(ds.accepted()) == 2
    assert [p.id for p in plan(PROMPTS, ds, s.opts)] == ["t:2", "t:3"]
    # next session: no rest, P2 keep, then "b" rejects it, it comes back, keep again, quit
    s2, _ = make(tmp_path, ["", "", "b", "", "", "q"], rest_s=0)
    run(s2)
    ds = dsm.load(tmp_path / "ds")
    t2 = [t for t in ds.takes.values() if t["prompt_id"] == "t:2"]
    assert sorted(t["status"] for t in t2) == ["accepted", "rejected"]
    assert any(t.get("history") for t in t2)
    assert len(ds.sessions) == 2


def test_passages_stay_in_order_in_mixed_mode(tmp_path):
    ds = dsm.load(tmp_path / "none")
    opts = CollectOptions(order="mixed", seed=3)
    q = plan(PROMPTS + PASSAGE, ds, opts)
    pos = [p.position for p in q if p.group]
    assert pos == [1, 2, 3]
    i = [k for k, p in enumerate(q) if p.group]
    assert i == list(range(i[0], i[0] + 3))
    assert len(plan(PROMPTS + PASSAGE, ds, CollectOptions(limit=2))) == 2


def test_quality_checks_reject_and_redo(tmp_path):
    # device loses ~30% of packets: the take is flagged and redone until the speaker skips
    s, ui = make(tmp_path, ["", "", "", "", "s"], faults=Faults(device_drop_prob=0.3, seed=1),
                 prompts=PROMPTS[:1])
    run(s)
    ds = dsm.load(tmp_path / "ds")
    t = [t for t in ds.takes.values() if t["kind"] != "rest"]
    assert t and all(x["status"] == "rejected" for x in t)
    assert any(r.startswith("loss:") for r in t[0]["reasons"])
    assert "Problem: loss" in ui.out.getvalue()


def test_no_signal_over_rest_is_flagged_but_can_be_kept(tmp_path):
    quiet = np.random.default_rng(2).normal(0, 5, 8000).astype(np.int16)
    s, ui = make(tmp_path, ["", "", "k"], audio=quiet, prompts=PROMPTS[:1])
    run(s)
    t = dsm.load(tmp_path / "ds").accepted()[0]
    assert t["reasons"][0].startswith("kept_despite: no_signal")


def test_link_drop_mid_take_reconnects_and_redoes(tmp_path):
    # the link drops after 5 packets of the first take: rejected, reconnect, same prompt again
    s, ui = make(tmp_path, ["", "", ""], faults=Faults(disconnect_after_packets=5), rest_s=0,
                 prompts=PROMPTS[:1])
    run(s)
    ds = dsm.load(tmp_path / "ds")
    takes = sorted(ds.takes.values(), key=lambda t: t["take_id"])
    assert takes[0]["status"] == "rejected" and takes[0]["reasons"][0].startswith("link_dropped")
    assert takes[1]["status"] == "accepted"
    assert "Reconnecting" in ui.out.getvalue()


def test_refuses_weak_security(tmp_path):
    s, _ = make(tmp_path, [""], security=1)
    with pytest.raises(SecurityPolicyError):
        run(s)
    assert not (tmp_path / "ds" / dsm.MANIFEST).exists()


def test_nothing_left(tmp_path):
    s, ui = make(tmp_path, ["", ""] * 4, rest_s=0)
    run(s)
    s2, ui2 = make(tmp_path, [""], rest_s=0)
    run(s2)
    assert "Nothing left to record" in ui2.out.getvalue()
