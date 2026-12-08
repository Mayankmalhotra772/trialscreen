import pytest

from trialscreen.jsonio import extract_json_object
from trialscreen.tools import build_tools, calc, convert_units, run_tool


@pytest.mark.parametrize("expr,expected", [
    ("72 / (1.75 ** 2)", "23.5102"), ("2 + 3 * 4", "14"), ("max(3, 9) - abs(-2)", "7"), ("1.6 >= 1.5", "True"),
])
def test_calc(expr, expected):
    assert calc(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "(1).__class__", "2 ** 1000", "x + 1"])
def test_calc_rejects_unsafe_or_huge(expr):
    assert calc(expr).startswith("ERROR")


def test_calc_division_by_zero():
    assert calc("1/0").startswith("ERROR")


@pytest.mark.parametrize("args,expected", [
    ((1.0, "mg/dL", "umol/L", "creatinine"), "88.42 umol/L"),
    ((88.42, "µmol/L", "mg/dL", "creatinine"), "1 mg/dL"),
    ((180, "mg/dL", "mmol/L", "glucose"), "9.991 mmol/L"),
    ((100.4, "F", "C", ""), "38 C"),
    ((7.0, "%", "mmol/mol", "hba1c"), "53.01 mmol/mol"),
    ((150000, "/uL", "10^9/L", "platelets"), "150 10^9/L"),
])
def test_convert_units(args, expected):
    assert convert_units(*args) == expected


def test_convert_units_unknown_pair():
    assert convert_units(1, "furlong", "mg/dL", "glucose").startswith("ERROR")


def test_run_tool_errors_are_returned_not_raised():
    tools = build_tools(drug_lookup=lambda drug: f"{drug}: stub")  # type: ignore[arg-type]
    assert run_tool(tools, "nope", {}).startswith("ERROR: unknown tool")
    assert run_tool(tools, "calc", {"wrong": 1}).startswith("ERROR: bad arguments")
    assert run_tool(tools, "calc", "1+1").startswith("ERROR")
    assert run_tool(tools, "drug_class", {"drug": "warfarin"}) == "warfarin: stub"


@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('Sure:\n```json\n{"a": {"b": [1, 2]}}\n```', {"a": {"b": [1, 2]}}),
    ('{"s": "has } brace and \\" quote"} trailing', {"s": 'has } brace and " quote'}),
    ('{bad json} then {"ok": true}', {"ok": True}),
    ("no object", None),
    ('{"unterminated": 1', None),
])
def test_extract_json_object(text, expected):
    assert extract_json_object(text) == expected
