"""Deterministic tools the criterion evaluator can call.

LLMs misread thresholds and fumble arithmetic and unit conversions; these are exactly the
steps eligibility checks depend on ("creatinine > 1.5 mg/dL", "BMI 18-35", "on anticoagulants").
Each tool takes JSON args and returns a short string; errors come back as "ERROR: ..." so
the agent can recover instead of crashing the run.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# --------------------------------------------------------------------------- calc

_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: dict[str, Callable[..., Any]] = {
    "min": min, "max": max, "abs": abs, "round": round,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
}
_COMPARE: dict[type, Callable[[Any, Any], bool]] = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
    ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        return _COMPARE[type(node.ops[0])](_eval(node.left), _eval(node.comparators[0]))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calc(expression: str) -> str:
    """Evaluate arithmetic (and a single comparison) without eval()."""
    if len(expression) > 200:
        return "ERROR: expression too long"
    try:
        result = _eval(ast.parse(expression, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError, OverflowError) as exc:
        return f"ERROR: {exc}"
    if isinstance(result, float):
        result = round(result, 4)
    return str(result)


# ----------------------------------------------------------------- unit conversion

# analyte -> (unit_a, unit_b, factor) meaning: value_in_b = value_in_a * factor
_LINEAR: dict[str, tuple[str, str, float]] = {
    "creatinine": ("mg/dl", "umol/l", 88.42),
    "glucose": ("mg/dl", "mmol/l", 1 / 18.016),
    "cholesterol": ("mg/dl", "mmol/l", 1 / 38.67),
    "ldl": ("mg/dl", "mmol/l", 1 / 38.67),
    "hdl": ("mg/dl", "mmol/l", 1 / 38.67),
    "triglycerides": ("mg/dl", "mmol/l", 1 / 88.57),
    "bilirubin": ("mg/dl", "umol/l", 17.1),
    "urea": ("mg/dl", "mmol/l", 0.357),
    "bun": ("mg/dl", "mmol/l", 0.357),
    "calcium": ("mg/dl", "mmol/l", 1 / 4.008),
    "hemoglobin": ("g/dl", "g/l", 10.0),
    "albumin": ("g/dl", "g/l", 10.0),
    "platelets": ("/ul", "10^9/l", 1 / 1000),
    "wbc": ("/ul", "10^9/l", 1 / 1000),
    "neutrophils": ("/ul", "10^9/l", 1 / 1000),
    "weight": ("lb", "kg", 0.45359237),
    "height": ("in", "cm", 2.54),
}
_UNIT_ALIASES = {
    "mg/dl": "mg/dl", "mgdl": "mg/dl", "mg/100ml": "mg/dl",
    "umol/l": "umol/l", "µmol/l": "umol/l", "μmol/l": "umol/l", "micromol/l": "umol/l",
    "mmol/l": "mmol/l", "mm": "mmol/l",
    "g/dl": "g/dl", "g/l": "g/l",
    "/ul": "/ul", "/mm3": "/ul", "cells/ul": "/ul", "/µl": "/ul", "/μl": "/ul", "cells/mm3": "/ul",
    "10^9/l": "10^9/l", "x10^9/l": "10^9/l", "10^3/ul": "10^9/l", "k/ul": "10^9/l", "x10^3/ul": "10^9/l",
    "lb": "lb", "lbs": "lb", "pounds": "lb", "kg": "kg",
    "in": "in", "inch": "in", "inches": "in", "cm": "cm",
    "f": "f", "°f": "f", "c": "c", "°c": "c",
    "%": "%", "mmol/mol": "mmol/mol",
}


def _norm_unit(unit: str) -> str:
    key = unit.strip().lower().replace(" ", "").replace("×", "x")
    return _UNIT_ALIASES.get(key, key)


def convert_units(value: float, from_unit: str, to_unit: str, analyte: str = "") -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "ERROR: value must be a number"
    src, dst = _norm_unit(from_unit), _norm_unit(to_unit)
    if src == dst:
        return f"{value:g} {to_unit}"
    if {src, dst} == {"f", "c"}:
        out = (value - 32) * 5 / 9 if src == "f" else value * 9 / 5 + 32
        return f"{out:.4g} {to_unit}"
    if {src, dst} == {"%", "mmol/mol"}:  # HbA1c, IFCC <-> NGSP
        out = (value - 2.15) * 10.929 if src == "%" else value / 10.929 + 2.15
        return f"{out:.4g} {to_unit}"
    name = analyte.strip().lower()
    candidates = [name] if name in _LINEAR else [k for k, (a, b, _) in _LINEAR.items() if {a, b} == {src, dst}]
    for key in candidates:
        a, b, factor = _LINEAR[key]
        if (src, dst) == (a, b):
            return f"{value * factor:.4g} {to_unit}"
        if (src, dst) == (b, a):
            return f"{value / factor:.4g} {to_unit}"
    return f"ERROR: no conversion from {from_unit} to {to_unit} for '{analyte}'"


# ------------------------------------------------------------------- drug classes

_RXCLASS_URL = "https://rxnav.nlm.nih.gov/REST/rxclass/class/byDrugName.json"


class DrugClassLookup:
    """ATC classes for a drug name via NLM RxClass, cached on disk (lookups are deterministic)."""

    def __init__(self, cache_file: Path | None = None, timeout_s: float = 10.0) -> None:
        self.cache_file = cache_file
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._cache: dict[str, str] = {}
        if cache_file and cache_file.exists():
            self._cache = json.loads(cache_file.read_text())

    def __call__(self, drug: str) -> str:
        name = drug.strip().lower()
        if not name or len(name) > 80:
            return "ERROR: give a single drug name"
        with self._lock:
            if name in self._cache:
                return self._cache[name]
        result = self._fetch(name)
        if not result.startswith("ERROR"):
            with self._lock:
                self._cache[name] = result
                if self.cache_file:
                    self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                    self.cache_file.write_text(json.dumps(self._cache, indent=0, sort_keys=True))
        return result

    def _fetch(self, name: str) -> str:
        query = urllib.parse.urlencode({"drugName": name, "relaSource": "ATC"})
        try:
            with urllib.request.urlopen(f"{_RXCLASS_URL}?{query}", timeout=self.timeout_s) as resp:
                data = json.load(resp)
        except Exception as exc:  # network failure must not kill a screening run
            return f"ERROR: lookup failed ({type(exc).__name__})"
        items = data.get("rxclassDrugInfoList", {}).get("rxclassDrugInfo", [])
        classes = sorted({(i["rxclassMinConceptItem"]["classId"], i["rxclassMinConceptItem"]["className"]) for i in items})
        if not classes:
            return f"{name}: no ATC class found"
        return f"{name}: " + "; ".join(f"{cid} {cname}" for cid, cname in classes[:6])


# ------------------------------------------------------------------------ registry


@dataclass(frozen=True)
class Tool:
    name: str
    signature: str
    description: str
    fn: Callable[..., str]


def build_tools(drug_lookup: DrugClassLookup | None = None) -> dict[str, Tool]:
    lookup = drug_lookup or DrugClassLookup()
    tools = [
        Tool("calc", '{"expression": "72 / (1.75 ** 2)"}',
             "arithmetic or one comparison, e.g. BMI, ages, time spans, 'x >= threshold'", calc),
        Tool("convert_units", '{"value": 1.8, "from_unit": "mg/dL", "to_unit": "umol/L", "analyte": "creatinine"}',
             "lab and body unit conversion (creatinine, glucose, lipids, bilirubin, Hb, counts, weight, height, temp, HbA1c)",
             convert_units),
        Tool("drug_class", '{"drug": "warfarin"}', "ATC drug classes, to check criteria about drug categories", lookup),
    ]
    return {t.name: t for t in tools}


def run_tool(tools: dict[str, Tool], name: str, args: Any) -> str:
    tool = tools.get(name)
    if tool is None:
        return f"ERROR: unknown tool '{name}'. Available: {', '.join(tools)}"
    if not isinstance(args, dict):
        return "ERROR: args must be a JSON object"
    try:
        return tool.fn(**args)
    except TypeError as exc:
        return f"ERROR: bad arguments for {name}: {exc}. Expected {tool.signature}"
