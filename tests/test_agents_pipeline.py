import json

from trialscreen.agents import CriterionEvaluator, SingleCriterionAgent, Verifier
from trialscreen.labels import Verdict
from trialscreen.pipeline import combine, screen_criterion
from trialscreen.tools import build_tools

TOOLS = build_tools(drug_lookup=lambda drug: f"{drug}: B01AA Vitamin K antagonists")  # type: ignore[arg-type]
FINAL_TRUE = json.dumps({"action": "final", "evidence": [1, "2", "x"], "reasoning": "r", "label": "TRUE"})


def point(v: Verdict) -> dict:
    return {x: (1.0 if x is v else 0.0) for x in Verdict}


def test_evaluator_runs_tool_then_answers(scripted):
    llm = scripted([json.dumps({"action": "tool", "tool": "calc", "args": {"expression": "2+2"}}), FINAL_TRUE])
    a = CriterionEvaluator(llm, TOOLS).assess("0. note", "inclusion", "BMI > 30")
    assert a.label is Verdict.TRUE and a.parsed
    assert a.evidence == [1, 2]
    assert a.tool_calls == [{"tool": "calc", "args": {"expression": "2+2"}, "result": "4"}]
    assert "TOOL_RESULT (calc): 4" in llm.requests[1][-1]["content"]
    assert a.trace.calls == 2


def test_evaluator_repairs_bad_json(scripted):
    llm = scripted(["I think it is true", FINAL_TRUE])
    a = CriterionEvaluator(llm, TOOLS).assess("0. note", "inclusion", "c")
    assert a.label is Verdict.TRUE and a.trace.calls == 2


def test_evaluator_escalates_when_never_parseable(scripted):
    llm = scripted(["nope", "still nope", "nope again"])
    a = CriterionEvaluator(llm, TOOLS).assess("0. note", "inclusion", "c")
    assert a.label is None and not a.parsed
    assert a.confidence == 0.25  # uniform: lowest possible, always escalated


def test_evaluator_stops_runaway_tool_loop(scripted):
    tool = json.dumps({"action": "tool", "tool": "calc", "args": {"expression": "1"}})
    llm = scripted([tool] * 10)
    a = CriterionEvaluator(llm, TOOLS, max_tool_calls=2).assess("0. note", "inclusion", "c")
    assert a.label is None and len(a.tool_calls) == 2 and a.trace.calls == 3


def test_verifier_disagreement_routes_to_human(scripted):
    llm = scripted([FINAL_TRUE, json.dumps({"issues": "misread negation", "label": "FALSE"})])
    out = screen_criterion(CriterionEvaluator(llm, TOOLS), Verifier(llm), "0. note", "exclusion", "c", "t")
    assert out["eval_label"] == "TRUE" and out["ver_label"] == "FALSE"
    assert out["agree"] is False and out["verified"] is True and out["calls"] == 2


def test_on_demand_skips_verifier_when_confident(scripted):
    llm = scripted([FINAL_TRUE])
    out = screen_criterion(CriterionEvaluator(llm, TOOLS), Verifier(llm), "0. note", "exclusion", "c", "t",
                           verify="on_demand", verify_below=0.9)
    assert out["verified"] is False and out["agree"] is True and out["calls"] == 1


def test_single_agent_baseline(scripted):
    llm = scripted([json.dumps({"evidence": [], "reasoning": "r", "label": "UNKNOWN"})])
    a = SingleCriterionAgent(llm).assess("0. note", "inclusion", "c")
    assert a.label is Verdict.UNKNOWN and a.trace.calls == 1


def test_combine():
    label, p, agree = combine(Verdict.TRUE, point(Verdict.TRUE), None, None)
    assert (label, p, agree) == (Verdict.TRUE, 1.0, True)
    label, p, agree = combine(Verdict.TRUE, point(Verdict.TRUE), Verdict.TRUE, point(Verdict.TRUE))
    assert agree and p == 1.0
    soft_true = {Verdict.TRUE: 0.9, Verdict.FALSE: 0.1, Verdict.UNKNOWN: 0.0, Verdict.NOT_APPLICABLE: 0.0}
    label, p, agree = combine(Verdict.TRUE, soft_true, Verdict.FALSE, point(Verdict.FALSE))
    assert label is Verdict.FALSE and not agree and abs(p - 0.55) < 1e-9
