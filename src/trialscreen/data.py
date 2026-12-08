"""Dataset loaders.

- Criterion level: 1,015 patient-criterion pairs labelled by clinical experts
  (ncbi/TrialGPT-Criterion-Annotations). The dataset's `training` column is NOT a random
  split: it is True exactly where GPT-4's label matched the experts' (881 rows) and False
  where GPT-4 was wrong (134 rows). It is kept as the `gpt4_hard` flag. The dev/test split
  here is made by patient (40% dev for prompt design and thresholds, 60% held-out test),
  so no patient note appears in both.
- Trial level: TREC Clinical Trials 2021 patients with candidate trials labelled
  2 = eligible, 1 = excluded, 0 = not relevant (TrialGPT's retrieved_trials.json).
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .labels import Verdict, from_trialgpt


@dataclass(frozen=True)
class CriterionItem:
    item_id: int
    patient_id: str
    note: str  # sentences already numbered "0. ...\n1. ..."
    trial_id: str
    trial_title: str
    criterion_type: str  # inclusion | exclusion
    criterion: str
    expert: Verdict
    expert_evidence: tuple[int, ...]
    gpt4: Verdict  # TrialGPT (GPT-4) prediction shipped with the dataset: an external reference
    split: str  # dev | test (by patient)
    gpt4_hard: bool  # GPT-4 got this one wrong


DEV_FRACTION = 0.4


def patient_split(patient_id: str) -> str:
    """Stable patient-level split: the same patient always lands in the same split."""
    bucket = int(hashlib.sha256(patient_id.encode()).hexdigest(), 16) % 1000
    return "dev" if bucket < DEV_FRACTION * 1000 else "test"


def _int_list(raw: object) -> tuple[int, ...]:
    try:
        values = ast.literal_eval(str(raw))
    except (ValueError, SyntaxError):
        return ()
    return tuple(sorted({int(v) for v in values})) if isinstance(values, (list, tuple)) else ()


def load_criterion_items(path: Path) -> list[CriterionItem]:
    df = pd.read_parquet(path)
    items = []
    for row in df.itertuples(index=False):
        items.append(
            CriterionItem(
                item_id=int(row.annotation_id),
                patient_id=str(row.patient_id),
                note=str(row.note).strip(),
                trial_id=str(row.trial_id),
                trial_title=str(row.trial_title),
                criterion_type=str(row.criterion_type).strip().lower(),
                criterion=str(row.criterion_text).strip(),
                expert=from_trialgpt(str(row.expert_eligibility)),
                expert_evidence=_int_list(row.expert_sentences),
                gpt4=from_trialgpt(str(row.gpt4_eligibility)),
                split=patient_split(str(row.patient_id)),
                gpt4_hard=not bool(row.training),
            )
        )
    return items


# ------------------------------------------------------------------- trial level

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def number_sentences(text: str) -> str:
    sentences = [s.strip() for s in _SENT_SPLIT.split(" ".join(text.split())) if s.strip()]
    return "\n".join(f"{i}. {s}" for i, s in enumerate(sentences))


_HEADER = re.compile(r"^(inclusion|exclusion)?\s*criteria\s*:?\s*$", re.IGNORECASE)


def split_criteria(text: str) -> list[str]:
    """Split a ClinicalTrials.gov criteria block into one criterion per paragraph/bullet."""
    text = re.sub(r"^\s*((inclusion|exclusion)\s+criteria)?\s*:", "", text.strip(), flags=re.IGNORECASE)
    out: list[str] = []
    for chunk in re.split(r"\n\s*\n", text):
        line = " ".join(chunk.split())
        line = re.sub(r"^(?:[-*•·]|\d{1,2}[.)])\s+", "", line)
        if len(line) < 5 or _HEADER.match(line):
            continue
        out.append(line)
    return out


@dataclass(frozen=True)
class Trial:
    nct_id: str
    title: str
    conditions: tuple[str, ...]
    summary: str
    inclusion: tuple[str, ...]
    exclusion: tuple[str, ...]


@dataclass(frozen=True)
class Pair:
    patient_id: str
    note: str  # numbered sentences
    trial: Trial
    gold: int  # 2 eligible, 1 excluded, 0 not relevant


def _trial(raw: dict) -> Trial:
    conditions = raw.get("diseases_list") or []
    return Trial(
        nct_id=raw["NCTID"],
        title=raw.get("brief_title", ""),
        conditions=tuple(str(c) for c in conditions),
        summary=raw.get("brief_summary", "") or "",
        inclusion=tuple(split_criteria(raw.get("inclusion_criteria", "") or "")),
        exclusion=tuple(split_criteria(raw.get("exclusion_criteria", "") or "")),
    )


def load_trec_pairs(path: Path, n_patients: int, per_label: int, seed: int = 0,
                    max_criteria: int = 40, exclude_patients: set[str] | None = None) -> list[Pair]:
    """Stratified sample: `per_label` trials of each gold label for `n_patients` patients.

    Trials with no parseable criteria or more than `max_criteria` criteria are skipped so one
    sprawling protocol cannot dominate the cost of a run. `exclude_patients` keeps a test
    sample disjoint from the patients used for development.
    """
    patients = json.loads(Path(path).read_text())
    rng = random.Random(seed)
    exclude = exclude_patients or set()
    usable = [p for p in patients if p["patient_id"] not in exclude
              and all(len(p.get(lab, [])) >= per_label for lab in ("0", "1", "2"))]
    chosen = sorted(rng.sample(usable, min(n_patients, len(usable))), key=lambda p: p["patient_id"])
    pairs: list[Pair] = []
    for patient in chosen:
        note = number_sentences(patient["patient"])
        for label in ("2", "1", "0"):
            trials = [_trial(t) for t in patient[label]]
            trials = [t for t in trials if 0 < len(t.inclusion) + len(t.exclusion) <= max_criteria]
            for trial in rng.sample(trials, min(per_label, len(trials))):
                pairs.append(Pair(patient["patient_id"], note, trial, int(label)))
    return pairs
