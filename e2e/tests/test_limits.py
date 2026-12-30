import run_limits as rl
import chain


def test_heldout_questions_and_voices():
    qs = chain.load_questions(rl.QUESTIONS)
    old = {q["prompt"] for q in chain.load_questions(chain.ROOT / "responder" / "eval" / "math_english_v1.jsonl")}
    assert len(qs) == 150 and len({q["id"] for q in qs}) == 150
    assert not old & {q["prompt"] for q in qs}
    who = rl.voices(qs)
    assert len(set(who.values())) == 10 and not set(who.values()) & set(chain.speakers())


def test_two_transcripts_are_only_shown_when_they_differ():
    q = {"id": "x", "prompt": "what is 2 plus 2"}
    heard = {("c", "a", "x"): "What is 2 plus 2?", ("c", "b", "x"): "what is 2 plus 2"}
    assert rl.model_input("fuse:c:a:b", q, heard) == "What is 2 plus 2?"
    heard["c", "b", "x"] = "what is 2 plus 3"
    both = rl.model_input("fuse:c:a:b", q, heard)
    assert "2 plus 2" in both and "2 plus 3" in both


def test_score_separates_wrong_from_asking_again():
    qs = [{"id": str(i), "category": "math_arithmetic", "prompt": f"q{i}", "answer_number": 4.0, "tolerance": 0.01}
          for i in range(3)]
    ans = {"q0": "It is 4.", "q1": "It is 5.", "q2": "Could you repeat that?"}
    rows = {k: {"reply": v, "outcome": "answered"} for k, v in ans.items()}
    rows["q0"]["outcome"] = "math_direct"
    assert rl.score("typed", qs, {}, rows) == {"math": 1, "english": 0, "asked_again": 1, "wrong": 1}
