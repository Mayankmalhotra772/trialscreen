"""Metrics: classification, evidence grounding, calibration, ranking, and routing."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np

VERDICT_NAMES = ("TRUE", "FALSE", "UNKNOWN", "NOT_APPLICABLE")


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    return float(np.mean([g == p for g, p in zip(gold, pred)])) if gold else float("nan")


def per_class(gold: Sequence[str], pred: Sequence[str], classes: Sequence[str] = VERDICT_NAMES) -> dict[str, dict[str, float]]:
    out = {}
    for c in classes:
        tp = sum(1 for g, p in zip(gold, pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, pred) if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    return out


def macro_f1(gold: Sequence[str], pred: Sequence[str], classes: Sequence[str] = VERDICT_NAMES) -> float:
    stats = per_class(gold, pred, classes)
    present = [c for c in classes if stats[c]["support"] > 0]
    return float(np.mean([stats[c]["f1"] for c in present])) if present else float("nan")


def confusion(gold: Sequence[str], pred: Sequence[str]) -> Counter:
    return Counter(zip(gold, pred))


def evidence_f1(gold_sets: Sequence[Sequence[int]], pred_sets: Sequence[Sequence[int]]) -> dict[str, float]:
    """Sentence-level grounding, averaged over items where experts cited at least one sentence."""
    precs, recs, f1s = [], [], []
    for g, p in zip(gold_sets, pred_sets):
        g, p = set(g), set(p)
        if not g:
            continue
        tp = len(g & p)
        prec = tp / len(p) if p else 0.0
        rec = tp / len(g)
        precs.append(prec)
        recs.append(rec)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"precision": float(np.mean(precs)), "recall": float(np.mean(recs)), "f1": float(np.mean(f1s)), "n": len(f1s)}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, float]:
    """Paired comparison of two systems on the same items (exact two-sided binomial test).
    `fixed`: b right where a was wrong; `broken`: b wrong where a was right."""
    fixed = sum(1 for x, y in zip(a_correct, b_correct) if not x and y)
    broken = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    n = fixed + broken
    if n == 0:
        return {"fixed": 0, "broken": 0, "p_value": 1.0}
    k = min(fixed, broken)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"fixed": fixed, "broken": broken, "p_value": min(1.0, 2 * tail)}


def expected_calibration_error(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    conf_a, corr_a = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf_a > lo) & (conf_a <= hi) if lo > 0 else (conf_a >= lo) & (conf_a <= hi)
        if mask.any():
            ece += mask.mean() * abs(corr_a[mask].mean() - conf_a[mask].mean())
    return float(ece)


# ------------------------------------------------------------------------- routing


def risk_coverage(conf: Sequence[float], correct: Sequence[bool], eligible: Sequence[bool] | None = None
                  ) -> list[tuple[float, float, float, int]]:
    """(threshold, coverage, error among auto-decided, n_auto) for every distinct threshold.
    `eligible` marks items that may be auto-decided at all (e.g. both agents agree)."""
    conf_a = np.asarray(conf, float)
    corr_a = np.asarray(correct, bool)
    elig_a = np.ones_like(corr_a) if eligible is None else np.asarray(eligible, bool)
    n = len(conf_a)
    points = []
    for t in sorted(set(conf_a.tolist()) | {1.01}):
        auto = elig_a & (conf_a >= t)
        k = int(auto.sum())
        err = float((~corr_a[auto]).mean()) if k else 0.0
        points.append((t, k / n if n else 0.0, err, k))
    return points


def select_threshold(conf: Sequence[float], correct: Sequence[bool], target_error: float,
                     eligible: Sequence[bool] | None = None, min_auto: int = 30) -> float:
    """Lowest threshold (max coverage) whose auto-decided error on this data is <= target.
    Returns 1.01 (nothing automated) when no threshold qualifies."""
    best_t, best_cov = 1.01, 0.0
    for t, cov, err, k in risk_coverage(conf, correct, eligible):
        if k >= min_auto and err <= target_error and cov > best_cov:
            best_t, best_cov = t, cov
    return best_t


def apply_threshold(conf: Sequence[float], correct: Sequence[bool], threshold: float,
                    eligible: Sequence[bool] | None = None) -> dict[str, float]:
    conf_a = np.asarray(conf, float)
    corr_a = np.asarray(correct, bool)
    elig_a = np.ones_like(corr_a) if eligible is None else np.asarray(eligible, bool)
    auto = elig_a & (conf_a >= threshold)
    k = int(auto.sum())
    errors = int((~corr_a[auto]).sum()) if k else 0
    lo, hi = wilson_interval(errors, k)
    return {"threshold": threshold, "coverage": k / len(conf_a) if len(conf_a) else 0.0,
            "auto_error": errors / k if k else 0.0, "auto_error_ci95": (lo, hi), "n_auto": k,
            "n": len(conf_a), "auto_errors": errors}


# ------------------------------------------------------------------------- ranking


def ndcg_at_k(gains_in_rank_order: Sequence[float], k: int) -> float:
    def dcg(gains: Sequence[float]) -> float:
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))

    ideal = dcg(sorted(gains_in_rank_order, reverse=True))
    return dcg(gains_in_rank_order) / ideal if ideal > 0 else 0.0


def precision_at_k(relevant_in_rank_order: Sequence[bool], k: int) -> float:
    top = list(relevant_in_rank_order[:k])
    return sum(top) / k if k else 0.0


def auroc(scores: Sequence[float], positive: Sequence[bool]) -> float:
    """Mann-Whitney AUROC with tie handling."""
    s = np.asarray(scores, float)
    y = np.asarray(positive, bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = s.argsort()
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
