import math

import pytest

from trialscreen.labels import (
    Verdict, from_trialgpt, mix, option_distribution, parse_verdict, to_trialgpt, verdict_distribution,
)
from trialscreen.llm import TokenLogprob


def lp(p: float) -> float:
    return math.log(p)


def test_distribution_from_separate_value_token():
    tokens = [
        TokenLogprob('{"', 0.0), TokenLogprob("label", 0.0), TokenLogprob('":', 0.0), TokenLogprob(' "', 0.0),
        TokenLogprob("TRUE", lp(0.7), [("TRUE", lp(0.7)), ("FALSE", lp(0.2)), ("UN", lp(0.1))]),
        TokenLogprob('"}', 0.0),
    ]
    dist = verdict_distribution(tokens)
    assert dist[Verdict.TRUE] == pytest.approx(0.7)
    assert dist[Verdict.FALSE] == pytest.approx(0.2)
    assert dist[Verdict.UNKNOWN] == pytest.approx(0.1)
    assert dist[Verdict.NOT_APPLICABLE] == 0.0


def test_distribution_when_quote_is_fused_into_value_token():
    tokens = [
        TokenLogprob('{"label": ', 0.0),
        TokenLogprob('"FAL', lp(0.6), [('"FAL', lp(0.6)), ('"NOT', lp(0.3)), ("garbage", lp(0.1))]),
        TokenLogprob('SE"}', 0.0),
    ]
    dist = verdict_distribution(tokens)
    assert dist[Verdict.FALSE] == pytest.approx(0.6 / 0.9)
    assert dist[Verdict.NOT_APPLICABLE] == pytest.approx(0.3 / 0.9)


def test_distribution_uses_last_label_key_and_handles_missing():
    assert verdict_distribution([TokenLogprob("no json here", 0.0)]) is None
    tokens = [TokenLogprob('{"label": "TRUE", "x": 1} {"label": "', 0.0),
              TokenLogprob("FALSE", lp(0.9), [("FALSE", lp(0.9)), ("TRUE", lp(0.1))])]
    assert verdict_distribution(tokens)[Verdict.FALSE] == pytest.approx(0.9)


def test_option_distribution_custom_key():
    tokens = [TokenLogprob('{"relevant": "', 0.0), TokenLogprob("YES", lp(0.8), [("YES", lp(0.8)), ("NO", lp(0.2))])]
    assert option_distribution(tokens, ("YES", "NO"), key="relevant") == pytest.approx({"YES": 0.8, "NO": 0.2})


@pytest.mark.parametrize("raw,expected", [
    ("TRUE", Verdict.TRUE), ("false", Verdict.FALSE), ("Not applicable", Verdict.NOT_APPLICABLE),
    ("N/A", Verdict.NOT_APPLICABLE), ("unknown", Verdict.UNKNOWN), ("maybe", None), (None, None),
])
def test_parse_verdict(raw, expected):
    assert parse_verdict(raw) is expected


def test_trialgpt_round_trip():
    for label in ("included", "not included", "not enough information", "not applicable"):
        assert to_trialgpt("inclusion", from_trialgpt(label)) == label
    for label in ("excluded", "not excluded", "not enough information", "not applicable"):
        assert to_trialgpt("exclusion", from_trialgpt(label)) == label


def test_mix_is_average():
    a = {v: 0.0 for v in Verdict} | {Verdict.TRUE: 1.0}
    b = {v: 0.0 for v in Verdict} | {Verdict.FALSE: 1.0}
    assert mix(a, b)[Verdict.TRUE] == pytest.approx(0.5)
