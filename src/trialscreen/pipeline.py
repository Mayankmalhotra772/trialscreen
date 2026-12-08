"""Orchestration: criterion-level screening and the patient-trial pipeline.

Criterion level:   evaluator (tools) -> verifier (always / on demand / never) -> combine
Trial level:       structure each protocol, triage every pair -> screen every criterion
                   -> aggregate in code (any-of groups, judgement items never automated)

Work is flattened into one task list per stage and run on a thread pool, so the shared
server always sees at most `max_concurrency` requests and never idles between trials.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

from .agents import (
    Assessment, CriteriaStructurer, CriterionEvaluator, SingleCriterionAgent, SingleTrialAgent, TrialTriage,
    Verifier,
)
from .aggregate import aggregate_trial
from .data import CriterionItem, Pair
from .labels import VERDICTS, Verdict, argmax, mix

T = TypeVar("T")
R = TypeVar("R")

VERIFY_MODES = ("always", "on_demand", "never")


def parallel_map(fn: Callable[[T], R], items: list[T], workers: int, label: str) -> list[R]:
    """Run fn over items with a thread pool, preserving order, with a progress line on stderr."""
    results: list[R | None] = [None] * len(items)
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
        for done, fut in enumerate(as_completed(futures), 1):
            results[futures[fut]] = fut.result()
            if done % 25 == 0 or done == len(items):
                rate = done / max(time.time() - started, 1e-6)
                print(f"\r[{label}] {done}/{len(items)}  {rate:.1f}/s", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return results  # type: ignore[return-value]


def _dist_json(dist: dict[Verdict, float] | None) -> dict[str, float] | None:
    return None if dist is None else {v.value: round(p, 6) for v, p in dist.items()}


def combine(eval_label: Verdict | None, eval_dist: dict[Verdict, float],
            ver_label: Verdict | None, ver_dist: dict[Verdict, float] | None) -> tuple[Verdict, float, bool]:
    """Final label, its probability, and whether the agents agree.

    Not verified -> the evaluator stands. Verified -> equal mixture of both distributions;
    agreement is a separate routing signal, because two confident agents that disagree must
    go to a human even if the mixture happens to look confident.
    """
    if ver_dist is None:
        label = eval_label or argmax(eval_dist)
        return label, eval_dist[label], eval_label is not None
    mixed = mix(eval_dist, ver_dist)
    label = argmax(mixed)
    return label, mixed[label], eval_label is not None and eval_label == ver_label


def screen_criterion(evaluator: CriterionEvaluator | SingleCriterionAgent, verifier: Verifier | None,
                     note: str, criterion_type: str, criterion: str, trial_title: str,
                     verify: str = "always", verify_below: float = 0.9) -> dict[str, Any]:
    if verify not in VERIFY_MODES:
        raise ValueError(f"verify must be one of {VERIFY_MODES}")
    a: Assessment = evaluator.assess(note, criterion_type, criterion, trial_title)
    run_verifier = (
        verifier is not None and a.parsed and (
            verify == "always" or (verify == "on_demand" and a.confidence < verify_below)
        )
    )
    review = verifier.review(note, criterion_type, criterion, trial_title, a) if run_verifier else None  # type: ignore[union-attr]
    final, confidence, agree = combine(a.label, a.dist, review.label if review else None,
                                       review.dist if review else None)
    calls = a.trace.calls + (review.trace.calls if review else 0)
    return {
        "eval_label": a.label.value if a.label else None,
        "eval_dist": _dist_json(a.dist),
        "eval_conf": round(a.confidence, 6),
        "evidence": a.evidence,
        "reasoning": a.reasoning,
        "tool_calls": a.tool_calls,
        "parsed": a.parsed,
        "logprob_conf": a.logprob_confidence,
        "verified": review is not None,
        "ver_label": review.label.value if review and review.label else None,
        "ver_dist": _dist_json(review.dist) if review else None,
        "ver_issues": review.issues if review else None,
        "final_label": final.value,
        "final_dist": _dist_json(mix(a.dist, review.dist) if review else a.dist),
        "confidence": round(confidence, 6),
        "agree": agree,
        "calls": calls,
        "eval_calls": a.trace.calls,
        "prompt_tokens": a.trace.prompt_tokens + (review.trace.prompt_tokens if review else 0),
        "completion_tokens": a.trace.completion_tokens + (review.trace.completion_tokens if review else 0),
        "latency_s": round(a.trace.latency_s + (review.trace.latency_s if review else 0.0), 3),
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --------------------------------------------------------------- criterion bench


def run_criterion_bench(items: list[CriterionItem], agent: CriterionEvaluator | SingleCriterionAgent,
                        verifier: Verifier | None, verify: str, workers: int) -> list[dict[str, Any]]:
    def one(item: CriterionItem) -> dict[str, Any]:
        out = screen_criterion(agent, verifier, item.note, item.criterion_type, item.criterion,
                               item.trial_title, verify=verify)
        return {
            "item_id": item.item_id, "split": item.split, "gpt4_hard": item.gpt4_hard,
            "patient_id": item.patient_id,
            "trial_id": item.trial_id, "criterion_type": item.criterion_type,
            "criterion": item.criterion, "expert": item.expert.value, "gpt4": item.gpt4.value,
            "expert_evidence": list(item.expert_evidence), **out,
        }

    return parallel_map(one, items, workers, "criteria")


# ------------------------------------------------------------------- trial bench


def run_trial_bench(pairs: list[Pair], triage: TrialTriage, structurer: CriteriaStructurer,
                    evaluator: CriterionEvaluator, verifier: Verifier, workers: int,
                    verify: str = "always", verify_below: float = 1.0) -> list[dict[str, Any]]:
    """Triage, structure and screen every pair (no early exit), so automation policies can be
    evaluated offline on the full record."""
    structures = parallel_map(
        lambda p: structurer.structure(p.trial.title, list(p.trial.inclusion), list(p.trial.exclusion)),
        pairs, workers, "structure")
    triaged = parallel_map(
        lambda p: triage.triage(p.note, p.trial.title, list(p.trial.conditions), p.trial.summary),
        pairs, workers, "triage")

    tasks = [(pi, f"{prefix}{k}", ctype, text) for pi, pair in enumerate(pairs)
             for prefix, ctype, crits in (("I", "inclusion", pair.trial.inclusion),
                                          ("E", "exclusion", pair.trial.exclusion))
             for k, text in enumerate(crits, 1)]

    def one(task: tuple[int, str, str, str]) -> dict[str, Any]:
        pi, item, ctype, text = task
        pair = pairs[pi]
        out = screen_criterion(evaluator, verifier, pair.note, ctype, text, pair.trial.title,
                               verify=verify, verify_below=verify_below)
        return {"pair": pi, "item": item, "criterion_type": ctype, "criterion": text, **out}

    screened = parallel_map(one, tasks, workers, "criteria")
    by_pair: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(pairs))}
    for row in screened:
        by_pair[row["pair"]].append(row)

    records = []
    for pi, pair in enumerate(pairs):
        tri = triaged[pi]
        crits = by_pair[pi]
        structure = structures[pi].as_dict()
        records.append({
            "patient_id": pair.patient_id, "nct_id": pair.trial.nct_id, "title": pair.trial.title,
            "gold": pair.gold, "p_relevant": round(tri.p_relevant, 6), "triage_reasoning": tri.reasoning,
            "triage_calls": tri.trace.calls, "structure": structure, "structure_calls": structures[pi].calls,
            "criteria": crits,
            **aggregate_trial(tri.p_relevant, crits, structure),
        })
    return records


def run_single_trial_bench(pairs: list[Pair], agent: SingleTrialAgent, workers: int) -> list[dict[str, Any]]:
    def one(pair: Pair) -> dict[str, Any]:
        j = agent.judge(pair.note, pair.trial.title, list(pair.trial.conditions), pair.trial.summary,
                        list(pair.trial.inclusion), list(pair.trial.exclusion))
        dist = j.dist
        return {
            "patient_id": pair.patient_id, "nct_id": pair.trial.nct_id, "gold": pair.gold,
            "dist": {k: round(v, 6) for k, v in dist.items()},
            "decision": max(dist, key=dist.get),  # type: ignore[arg-type]
            "score": round(2 * dist["ELIGIBLE"] + dist["NOT_ELIGIBLE"], 6),
            "reasoning": j.reasoning, "calls": j.trace.calls,
            "prompt_tokens": j.trace.prompt_tokens, "completion_tokens": j.trace.completion_tokens,
        }

    return parallel_map(one, pairs, workers, "single-trial")


__all__ = ["VERIFY_MODES", "VERDICTS", "combine", "parallel_map", "read_jsonl", "run_criterion_bench",
           "run_single_trial_bench", "run_trial_bench", "screen_criterion", "write_jsonl", "asdict"]
