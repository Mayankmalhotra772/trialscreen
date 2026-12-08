"""The redesigned coordinator workflow, and how its automation thresholds are chosen.

Today: a coordinator reads every criterion of every candidate trial.
Redesigned:
  - a trial is ruled out automatically if triage is at least `tau_triage` sure it is unrelated,
    or if a unit of logic disqualifies the patient and every criterion in it was decided
    automatically (both agents agree, confidence at least `tau_criterion`);
  - for every other trial the coordinator reviews only the escalated criteria plus all
    judgement items; confident non-disqualifying answers are shown pre-filled.

The costly error is a false rule-out: an eligible patient who is never offered the trial.
Thresholds are chosen on a dev sample to keep that rate under a target and maximise the work
taken off the coordinator, then applied unchanged to fresh patients.
"""

from __future__ import annotations

import itertools
from typing import Any

from .aggregate import is_disqualifying, logic_units

NEVER = 1.01  # a threshold no probability reaches: this step is never automated
GRID = (0.99, 0.999, 0.9999, 0.99995, 0.99998, 0.99999, 0.999995, NEVER)


def _auto(c: dict[str, Any], tau: float) -> bool:
    return c["confidence"] >= tau and c["agree"] and c.get("parsed", True)


def simulate(records: list[dict[str, Any]], tau_triage: float, tau_criterion: float) -> dict[str, Any]:
    total = reviewed = ruled_out = eligible = false_rule_outs = excluded_caught = excluded = 0
    for r in records:
        units, judgement = logic_units(r["criteria"], r.get("structure"))
        countable = [c for unit in units for c in unit] + judgement
        total += len(countable)
        triage_out = (1.0 - r["p_relevant"]) >= tau_triage
        unit_out = any(
            all(_auto(c, tau_criterion) for c in unit)
            and (all(c["final_label"] == "FALSE" for c in unit) if len(unit) > 1
                 else is_disqualifying(unit[0]["criterion_type"], unit[0]["final_label"]))
            for unit in units)
        out = triage_out or unit_out
        ruled_out += out
        if not out:
            reviewed += sum(not _auto(c, tau_criterion) for unit in units for c in unit) + len(judgement)
        if r["gold"] == 2:
            eligible += 1
            false_rule_outs += out
        elif r["gold"] < 2:
            excluded += 1
            excluded_caught += out
    return {
        "tau_triage": tau_triage, "tau_criterion": tau_criterion,
        "criteria_total": total, "criteria_reviewed": reviewed,
        "review_share": reviewed / total if total else 0.0,
        "pairs": len(records), "pairs_ruled_out": ruled_out,
        "eligible_pairs": eligible, "false_rule_outs": false_rule_outs,
        "false_rule_out_rate": false_rule_outs / eligible if eligible else 0.0,
        "ineligible_pairs": excluded, "ineligible_ruled_out": excluded_caught,
    }


def select_policy(records: list[dict[str, Any]], max_false_rule_out: float) -> dict[str, Any]:
    """Pick (tau_triage, tau_criterion) that keeps false rule-outs <= target and leaves the
    coordinator the least work. Falls back to no automation when nothing qualifies."""
    best = simulate(records, NEVER, NEVER)
    for t_tri, t_crit in itertools.product(GRID, GRID):
        res = simulate(records, t_tri, t_crit)
        if res["false_rule_out_rate"] <= max_false_rule_out and res["criteria_reviewed"] < best["criteria_reviewed"]:
            best = res
    return best
