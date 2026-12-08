import json

from trialscreen.agents import CriteriaStructurer
from trialscreen.aggregate import aggregate_trial, logic_units
from trialscreen.workflow import NEVER, select_policy, simulate


def crit(item, ctype, label, conf=0.9999, agree=True):
    p_false = 1.0 if label == "FALSE" else 0.0
    p_true = 1.0 if label == "TRUE" else 0.0
    return {"item": item, "criterion_type": ctype, "final_label": label, "confidence": conf, "agree": agree,
            "parsed": True, "final_dist": {"TRUE": p_true, "FALSE": p_false, "UNKNOWN": 1 - p_true - p_false,
                                           "NOT_APPLICABLE": 0.0}}


def test_structurer_validates_ids(scripted):
    reply = {"any_of": [["I2", "i3", "E1", "I9"], ["I3", "I4"]], "not_criteria": ["I1", "X7"], "judgement": ["E2"]}
    llm = scripted([json.dumps(reply)])
    s = CriteriaStructurer(llm).structure("t", ["lead-in:", "a", "b", "c"], ["e1", "e2"])
    assert s.any_of == [["I2", "I3"]]  # E1 and I9 dropped; I3 already used, so the second group is too small
    assert s.not_criteria == ["I1"] and s.judgement == ["E2"]


def test_structurer_falls_back_to_flat(scripted):
    s = CriteriaStructurer(scripted(["no", "no", "no"])).structure("t", ["a"], [])
    assert not s.parsed and s.any_of == []


def test_any_of_group_disqualifies_only_when_all_alternatives_fail():
    structure = {"any_of": [["I2", "I3"]], "not_criteria": ["I1"], "judgement": ["E2"]}
    criteria = [crit("I1", "inclusion", "FALSE"), crit("I2", "inclusion", "FALSE"), crit("I3", "inclusion", "TRUE"),
                crit("E1", "exclusion", "FALSE"), crit("E2", "exclusion", "TRUE")]
    out = aggregate_trial(0.9, criteria, structure)
    # I1 is a heading, I2/I3 an any-of group with one alternative met, E2 is judgement -> eligible
    assert out["decision"] == "ELIGIBLE" and out["n_units"] == 2 and out["n_judgement"] == 1
    criteria[2] = crit("I3", "inclusion", "FALSE")
    assert aggregate_trial(0.9, criteria, structure)["decision"] == "NOT_ELIGIBLE"
    assert aggregate_trial(0.9, criteria, None)["decision"] == "NOT_ELIGIBLE"  # flat: every item mandatory
    units, judgement = logic_units(criteria, structure)
    assert [len(u) for u in units] == [2, 1] and judgement[0]["item"] == "E2"


def record(gold, p_relevant, criteria, structure=None):
    return {"gold": gold, "p_relevant": p_relevant, "criteria": criteria, "structure": structure}


def test_simulate_and_select_policy():
    recs = [
        record(2, 0.99, [crit("I1", "inclusion", "TRUE"), crit("E1", "exclusion", "FALSE", conf=0.5)]),
        record(2, 0.99, [crit("I1", "inclusion", "FALSE", conf=0.995)]),  # would be a false rule-out
        record(1, 0.99, [crit("E1", "exclusion", "TRUE", conf=0.99999)]),
        record(0, 0.00001, [crit("I1", "inclusion", "UNKNOWN", conf=0.5)]),
    ]
    none = simulate(recs, NEVER, NEVER)
    assert none["pairs_ruled_out"] == 0 and none["criteria_reviewed"] == 5  # nothing automated: all reviewed
    loose = simulate(recs, 0.999, 0.99)
    assert loose["false_rule_outs"] == 1 and loose["pairs_ruled_out"] == 3
    best = select_policy(recs, max_false_rule_out=0.0)
    assert best["false_rule_outs"] == 0 and best["pairs_ruled_out"] == 2
    assert best["tau_criterion"] > 0.995
