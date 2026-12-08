import pytest

from trialscreen.aggregate import aggregate_trial, disqualify_prob, is_disqualifying
from trialscreen.data import number_sentences, patient_split, split_criteria
from trialscreen.metrics import (
    apply_threshold, auroc, evidence_f1, macro_f1, ndcg_at_k, risk_coverage, select_threshold,
)


def crit(ctype, label, dist, item=None):
    return {"item": item, "criterion_type": ctype, "final_label": label, "final_dist": dist}


def test_disqualification_logic():
    assert is_disqualifying("inclusion", "FALSE") and is_disqualifying("exclusion", "TRUE")
    assert not is_disqualifying("inclusion", "UNKNOWN") and not is_disqualifying("exclusion", "FALSE")
    assert disqualify_prob("inclusion", {"FALSE": 0.3, "TRUE": 0.7}) == 0.3
    assert disqualify_prob("exclusion", {"FALSE": 0.3, "TRUE": 0.7}) == 0.7


def test_aggregate_decisions():
    ok = [crit("inclusion", "TRUE", {"TRUE": 0.9, "FALSE": 0.1}), crit("exclusion", "FALSE", {"TRUE": 0.2, "FALSE": 0.8})]
    out = aggregate_trial(0.9, ok)
    assert out["decision"] == "ELIGIBLE"
    assert out["p_eligible"] == pytest.approx(0.9 * 0.8)
    assert out["score"] == pytest.approx(0.9 * (1 + 0.72))
    bad = ok + [crit("exclusion", "TRUE", {"TRUE": 0.95, "FALSE": 0.05}, item="E2")]
    assert aggregate_trial(0.9, bad)["decision"] == "NOT_ELIGIBLE"
    assert aggregate_trial(0.9, bad)["disqualifiers"] == [["E2"]]
    assert aggregate_trial(0.2, ok)["decision"] == "UNRELATED"


def test_split_criteria_and_sentences():
    block = "Inclusion Criteria:\n\n - Age 18 or older\n\n 2. Diagnosis of\n type 2 diabetes\n\n ok\n\n Exclusion Criteria:"
    assert split_criteria(block) == ["Age 18 or older", "Diagnosis of type 2 diabetes"]
    assert split_criteria(": \n\n No clinical diagnosis of PD") == ["No clinical diagnosis of PD"]
    assert number_sentences("A 45-year-old man. He has pain! BP 120/80.") == \
        "0. A 45-year-old man.\n1. He has pain!\n2. BP 120/80."


def test_patient_split_is_stable():
    assert patient_split("trec-20211") == patient_split("trec-20211")
    assert {patient_split(f"p{i}") for i in range(50)} == {"dev", "test"}


def test_ranking_metrics():
    assert ndcg_at_k([2, 1, 0], 3) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 2], 3) < 1.0
    assert auroc([0.9, 0.8, 0.3, 0.1], [True, True, False, False]) == 1.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5


def test_classification_and_evidence_metrics():
    assert macro_f1(["TRUE", "FALSE"], ["TRUE", "FALSE"]) == 1.0
    ev = evidence_f1([[1, 2], [], [3]], [[1], [5], [3]])
    assert ev["n"] == 2 and ev["precision"] == 1.0 and ev["recall"] == pytest.approx(0.75)


def test_threshold_selection_hits_target():
    conf = [0.99, 0.98, 0.97, 0.9, 0.8, 0.6]
    correct = [True, True, True, True, False, False]
    t = select_threshold(conf, correct, target_error=0.0, min_auto=1)
    assert t == 0.9
    res = apply_threshold(conf, correct, t)
    assert res["coverage"] == pytest.approx(4 / 6) and res["auto_error"] == 0.0
    assert select_threshold(conf, correct, 0.0, min_auto=10) == 1.01  # never enough evidence
    agree = [True, True, False, True, True, True]
    assert apply_threshold(conf, correct, 0.9, agree)["n_auto"] == 3
    assert risk_coverage(conf, correct)[-1][3] == 0  # threshold 1.01 automates nothing


def test_mcnemar_exact():
    from trialscreen.metrics import mcnemar_exact
    a = [True] * 5 + [False] * 10
    b = [True] * 5 + [True] * 10
    res = mcnemar_exact(a, b)
    assert res["fixed"] == 10 and res["broken"] == 0
    assert res["p_value"] == pytest.approx(2 / 2 ** 10)
    assert mcnemar_exact([True], [True])["p_value"] == 1.0
