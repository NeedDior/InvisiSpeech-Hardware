from fractions import Fraction

import pytest

from invisitalk.llm import Backend, LLMReply
from invisitalk.mathsolve import MathError, contradicts, evaluate, format_number, numbers_in, run_calcs, solve_spoken
from invisitalk.pipeline import CALC_FAILED_REPLY, Responder


@pytest.mark.parametrize("q,ans", [
    ("What is 17 times 23?", "17 times 23 is 391."),
    ("what's seventeen times twenty three", "17 times 23 is 391."),
    ("What's 15% of 80?", "15 percent of 80 is 12."),
    ("what is twelve percent of three hundred fifty", "12 percent of 350 is 42."),
    ("square root of 144", "The square root of 144 is 12."),
    ("what is 2 to the power of 10", "2 to the power of 10 is 1024."),
    ("What is 1,250 divided by 5?", "1250 divided by 5 is 250."),
    ("what is 7 squared", "7 squared is 49."),
    ("what is one divided by three", "1 divided by 3 is about 0.333333."),
    ("what is 0.1 plus 0.2", "0.1 plus 0.2 is 0.3."),
    ("what's 12 x 12", "12 times 12 is 144."),
    ("What is 2 plus 3 times 4?", "2 plus 3 times 4 is 14."),
    ("what is 9 minus 15", "9 minus 15 is -6."),
    ("what is two point five times four", "2.5 times 4 is 10."),
    ("what is one hundred and twenty five times four", "125 times 4 is 500."),
    ("what is two hundred and five minus one hundred and ten", "205 minus 110 is 95."),
    ("what is one thousand two hundred and thirty four plus one", "1234 plus 1 is 1235."),
])
def test_spoken_math(q, ans):
    assert solve_spoken(q).answer == ans


@pytest.mark.parametrize("q", ["what is the capital of France", "what is 5", "how do you spell necessary",
                               "what is 3 apples plus 4 apples", "call my mother", "what is 5 divided by 0",
                               "what is 100 plus 10 percent", "what is 100 minus 10%",   # 110 and 90 to most people
                               "one two three plus four", "what is twelve fifteen plus one", "what is 3 and 4"])
def test_not_plain_math_goes_to_llm(q):
    assert solve_spoken(q) is None


def test_evaluate_is_exact_and_safe():
    assert evaluate("1/3*3") == 1 and evaluate("0.1+0.2") == Fraction(3, 10)
    assert evaluate("2**64") == 18446744073709551616 and evaluate("10!") == 3628800
    assert evaluate("1,000,000 / 4") == 250000 and evaluate("15% * 80") == 12
    for bad in ["__import__('os').system('ls')", "().__class__", "9**9**9", "open('x')", "x", "1/0",
                "sqrt(-1)", "a" * 400]:
        with pytest.raises(MathError):
            evaluate(bad)


def test_format_number():
    assert format_number(Fraction(391)) == "391" and format_number(Fraction(1, 3)) == "0.333333"
    assert format_number(2.0 ** 100) == "1.26765 times 10 to the 30"
    assert format_number(Fraction(-6)) == "-6"


def test_run_calcs():
    assert run_calcs("CALC: 1847*0.15\nCALC: 1/0") == [("1847*0.15", "277.05"), ("1/0", "error: division by zero")]


class Scripted(Backend):
    name, model = "scripted", "s"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, system, messages):
        self.calls.append([dict(m) for m in messages])
        return LLMReply(self.replies.pop(0), self.model, self.name)


def test_calculator_round_trip():
    b = Scripted(["CALC: 3*4.25\nCALC: 20-12.75", "The three coffees cost 12.75, so your change is 7.25."])
    t = Responder(b).handle("I buy three coffees at 4.25 each and pay with a twenty, what change do I get")
    assert t.outcome == "answered" and t.calcs == [["3*4.25", "12.75"], ["20-12.75", "7.25"]]
    assert "RESULT: 3*4.25 = 12.75" in b.calls[1][-1]["content"]
    assert t.reply_raw.endswith("7.25.") and t.llm["calc_rounds"] == 1


def test_calc_lines_are_never_spoken():
    b = Scripted(["CALC: 2+2"] * 5)
    t = Responder(b).handle("a hard word problem about trains leaving stations")
    assert t.reply_raw == CALC_FAILED_REPLY and len(b.calls) == 4


def test_direct_math_skips_llm_and_is_spoken(tts, tmp_path):
    from invisitalk.speech import WavPlayer
    b = Scripted([])
    t = Responder(b, tts, WavPlayer(tmp_path / "m.wav")).handle("what is 17 times 23")
    assert t.outcome == "math_direct" and b.calls == [] and t.reply_spoken == "17 times 23 is 391."
    # low confidence (lost audio) goes to the LLM, which can ask to confirm
    b = Scripted(["Did you mean 17 times 23?"])
    t = Responder(b).handle("what is 17 times 23", loss_ratio=0.2)
    assert t.outcome == "answered" and len(b.calls) == 1


def test_eval_grader():
    from invisitalk.qa_eval import grade, load, numbers_in, spelled_letters
    items = {i["id"]: i for i in load()}
    assert len(items) == 58
    assert grade(items["a01"], "17 times 23 is 391.") and not grade(items["a01"], "It's about 390.")
    assert grade(items["a06"], "That is six hundred forty five thousand four hundred ninety eight.")
    assert grade(items["w07"], "About 37.8 degrees Celsius.") and grade(items["a13"], "It's 11,347.")
    assert spelled_letters("It's spelled N-E-C-E-S-S-A-R-Y.") == ["necessary"]
    assert grade(items["s01"], "N, E, C, E, S, S, A, R, Y.") and not grade(items["s01"], "Necessary.")
    assert not grade(items["s01"], "N-E-C-C-E-S-A-R-Y")
    assert grade(items["g02"], "He and I went to the store.") and not grade(items["g02"], "Me and him went.")
    assert grade(items["d02"], "Lasting a very short time.")
    assert numbers_in("minus six") == [6.0] or numbers_in("-6") == [-6.0]


def test_eval_runs_end_to_end(tmp_path):
    from invisitalk.cli import main
    assert main(["evalqa", "--backend", "echo", "--only", "math_arith", "--out", str(tmp_path), "--name", "x"]) == 0
    import json
    s = json.loads((tmp_path / "x.json").read_text())["summary"]["math_arithmetic"]
    assert s["direct_math"] == s["correct"] == s["n"] == 14


def test_repeated_factors_reach_the_math_solver_intact():
    b = Scripted([])
    assert Responder(b).handle("what is five times five times five").reply_raw == "5 times 5 times 5 is 125."
    assert Responder(b).handle("what is 2 plus 2 plus 2").reply_raw == "2 plus 2 plus 2 is 6."
    assert b.calls == []


def test_numbers_in_replies():
    assert 17.2 in numbers_in("The tip is seventeen dollars and twenty cents.")
    assert numbers_in("It is 1,250.") == [1250.0]


def test_reply_that_contradicts_the_calculator_is_not_spoken():
    # Seen with qwen3.5:4b: RESULT 17.2, reply "eight dollars and sixty-four cents".
    wrong = "The tip is eight dollars and sixty-four cents."
    b = Scripted(["CALC: 86*0.2", wrong, "The tip is 17.2 dollars."])
    t = Responder(b).handle("what is a twenty percent tip on a bill of eighty six dollar")
    assert t.reply_raw == "The tip is 17.2 dollars." and t.llm["contradicted_calculator"] == wrong
    b = Scripted(["CALC: 86*0.2", wrong, wrong])
    assert Responder(b).handle("a twenty percent tip on eighty six dollar").reply_raw == "The calculator says 17.2."
    # After a failed calculation there is nothing sure to check against: keep the model's answer.
    b = Scripted(["CALC: 156/12\nCALC: foo", "You need 9 rolls of fence."])
    assert Responder(b).handle("how many rolls of fence").reply_raw == "You need 9 rolls of fence."


def test_rounded_replies_do_not_count_as_contradictions():
    assert not contradicts("You need 3 buses.", ["2.844444444"])
    assert not contradicts("It is about 38 degrees.", ["37.77777778"])
    assert not contradicts("Yes, that is cheaper.", ["12"])
    assert not contradicts("The change is five dollars.", ["12", "3", "5"])
    assert contradicts("It is 40.", ["12", "31.5"])


def test_calculator_accepts_references_to_earlier_results():
    # All of these came from qwen3.5:4b and used to be errors.
    assert run_calcs("CALC: 4*3 + 2*1.5\nCALC: 20 - RESULT")[1][1] == "5"
    assert run_calcs("CALC: 20 - RESULT", ["12", "15"])[0][1] == "5"
    assert run_calcs("CALC: 30*0.4\nCALC: 30/3\nCALC: 30 - (RESULT 1 + RESULT 2)")[2][1] == "8"
    assert run_calcs("CALC: 30 - (CALC: 30 * 0.40) - (CALC: 30 * (1/3))")[0][1] == "8"
    assert run_calcs("CALC: x = 15 / 3")[0][1] == "5"
    assert run_calcs("CALC: 20 - RESULT")[0][1].startswith("error")
