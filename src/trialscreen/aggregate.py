"""Trial-level eligibility from criterion results. Plain code, no LLM: once the protocol's
structure is known, the inclusion/exclusion logic is fixed, so it is enforced deterministically
and every decision can be traced to the criteria that caused it.

Units of logic:
- a mandatory inclusion item disqualifies when it is not met (FALSE);
- an any-of inclusion group disqualifies only when every alternative is not met;
- an exclusion item disqualifies when it is met (TRUE);
- non-criteria (headings, definitions) are ignored;
- judgement items (investigator opinion, consent, compliance) never disqualify automatically:
  they always go to a human.
"""

from __future__ import annotations

import math
from typing import Any

RELEVANCE_CUTOFF = 0.5


def disqualify_prob(criterion_type: str, dist: dict[str, float]) -> float:
    """P(this criterion rules the patient out): an unmet inclusion or a met exclusion.
    UNKNOWN and NOT_APPLICABLE never disqualify on their own; they go to a human."""
    return dist.get("FALSE", 0.0) if criterion_type == "inclusion" else dist.get("TRUE", 0.0)


def is_disqualifying(criterion_type: str, label: str) -> bool:
    return (criterion_type == "inclusion" and label == "FALSE") or (
        criterion_type == "exclusion" and label == "TRUE")


def logic_units(criteria: list[dict[str, Any]], structure: dict[str, Any] | None
                ) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Split criteria into units of logic (each a list of alternatives) and judgement items."""
    structure = structure or {}
    by_id = {c.get("item"): c for c in criteria}
    skip = set(structure.get("not_criteria", []))
    judgement_ids = set(structure.get("judgement", []))
    grouped: set[str] = set()
    units: list[list[dict[str, Any]]] = []
    for group in structure.get("any_of", []):
        members = [by_id[i] for i in group if i in by_id and i not in skip and i not in judgement_ids]
        if len(members) >= 2:
            units.append(members)
            grouped.update(m["item"] for m in members)
    for c in criteria:
        item = c.get("item")
        if item in skip or item in judgement_ids or item in grouped:
            continue
        units.append([c])
    judgement = [by_id[i] for i in judgement_ids if i in by_id and i not in skip]
    return units, judgement


def unit_disqualify_prob(unit: list[dict[str, Any]]) -> float:
    if len(unit) == 1:
        return disqualify_prob(unit[0]["criterion_type"], unit[0]["final_dist"])
    return math.prod(c["final_dist"].get("FALSE", 0.0) for c in unit)  # every alternative unmet


def unit_disqualifies(unit: list[dict[str, Any]]) -> bool:
    if len(unit) == 1:
        return is_disqualifying(unit[0]["criterion_type"], unit[0]["final_label"])
    return all(c["final_label"] == "FALSE" for c in unit)


def aggregate_trial(p_relevant: float, criteria: list[dict[str, Any]],
                    structure: dict[str, Any] | None = None) -> dict[str, Any]:
    units, judgement = logic_units(criteria, structure)
    p_eligible = 1.0
    for unit in units:
        p_eligible *= 1.0 - unit_disqualify_prob(unit)
    disqualifiers = [[c.get("item") for c in unit] for unit in units if unit_disqualifies(unit)]
    if p_relevant < RELEVANCE_CUTOFF:
        decision = "UNRELATED"
    elif disqualifiers:
        decision = "NOT_ELIGIBLE"
    else:
        decision = "ELIGIBLE"
    return {
        "p_eligible": round(p_eligible, 6),
        "decision": decision,
        "disqualifiers": disqualifiers,
        # Expected TREC gain (2 eligible, 1 excluded, 0 unrelated) used for ranking.
        "score": round(p_relevant * (1.0 + p_eligible), 6),
        "n_criteria": len(criteria),
        "n_units": len(units),
        "n_judgement": len(judgement),
        "log_p_eligible": round(math.log(max(p_eligible, 1e-12)), 4),
    }
