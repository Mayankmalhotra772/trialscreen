"""Build the results report from finished runs.

Criterion level (runs dev_multi, dev_single, test_multi, test_single):
  system comparison, then the routing result: thresholds are chosen on dev for a target
  auto-decision error and applied unchanged to the held-out test split.
Trial level (runs trials_multi, trials_single): decision quality, ranking, cost, and a
  simulation of the redesigned coordinator workflow.

Writes runs/results/{report.md, summary.json, risk_coverage.png, reliability.png, review_queue.html}.
"""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .aggregate import is_disqualifying  # noqa: E402
from .data import load_criterion_items  # noqa: E402
from .metrics import (  # noqa: E402
    VERDICT_NAMES, accuracy, apply_threshold, mcnemar_exact, auroc, evidence_f1, expected_calibration_error, macro_f1,
    ndcg_at_k, per_class, precision_at_k, risk_coverage, select_threshold, wilson_interval,
)
from .pipeline import read_jsonl  # noqa: E402
from .workflow import select_policy, simulate  # noqa: E402

# On-demand verification calls the verifier for the least certain share of the evaluator's
# answers; the cut-off is the dev-split quantile of evaluator confidence.
VERIFY_SHARE = 0.30
TARGETS = (0.10, 0.15, 0.20)

SYSTEMS = {
    "single": "Single agent (1 call, no tools)",
    "evaluator": "Evaluator agent (tool-enabled)",
    "on_demand": f"+ Verifier on demand (least certain {int(VERIFY_SHARE * 100)}%)",
    "always": "+ Verifier always (full multi-agent)",
}


def verify_cutoff(dev_multi_rows: list[dict[str, Any]]) -> float:
    return float(np.quantile([r["eval_conf"] for r in dev_multi_rows], VERIFY_SHARE))


def _eval_calls(r: dict[str, Any]) -> int:
    return r.get("eval_calls", r["calls"] - (1 if r["verified"] else 0))


def view(rows: list[dict[str, Any]], system: str, verify_below: float = 1.0) -> list[dict[str, Any]]:
    """Per-item (label, confidence, may_automate, calls) for one system configuration.
    The evaluator-only and on-demand views are derived from the always-verified run: the
    evaluator's output is identical, so no extra model calls are needed to ablate."""
    out = []
    for r in rows:
        if system == "single":
            v = (r["final_label"], r["confidence"], r["parsed"], r["calls"], r["evidence"])
        elif system == "evaluator":
            v = (r["eval_label"] or "UNKNOWN", r["eval_conf"], r["parsed"], _eval_calls(r), r["evidence"])
        elif system == "on_demand":
            if r["eval_conf"] >= verify_below:
                v = (r["eval_label"] or "UNKNOWN", r["eval_conf"], r["parsed"], _eval_calls(r), r["evidence"])
            else:
                v = (r["final_label"], r["confidence"], r["agree"], r["calls"], r["evidence"])
        elif system == "always":
            v = (r["final_label"], r["confidence"], r["agree"], r["calls"], r["evidence"])
        else:
            raise ValueError(system)
        label, conf, may_auto, calls, evidence = v
        out.append({"label": label, "conf": conf, "may_auto": bool(may_auto), "calls": calls,
                    "evidence": evidence, "correct": label == r["expert"], "expert": r["expert"],
                    "ctype": r["criterion_type"],
                    "rule_out": is_disqualifying(r["criterion_type"], label),
                    "gold_rule_out": is_disqualifying(r["criterion_type"], r["expert"]),
                    "hard": r.get("gpt4_hard", False), "expert_evidence": r["expert_evidence"]})
    return out


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _ci(k: int, n: int) -> str:
    lo, hi = wilson_interval(k, n)
    return f"{_pct(k / n)} [{100 * lo:.1f}-{100 * hi:.1f}]" if n else "n/a"


# ---------------------------------------------------------------- criterion level


def _paired_note(single_rows: list[dict[str, Any]], multi_rows: list[dict[str, Any]]) -> str:
    """Exact McNemar test for each ablation step, paired on the same test criteria."""
    single = {r["item_id"]: r["final_label"] == r["expert"] for r in single_rows}
    multi = [r for r in multi_rows if r["item_id"] in single]
    s = [single[r["item_id"]] for r in multi]
    e = [r["eval_label"] == r["expert"] for r in multi]
    f = [r["final_label"] == r["expert"] for r in multi]
    steps = [("single agent -> evaluator", s, e), ("evaluator -> + verifier", e, f),
             ("single agent -> full multi-agent", s, f)]
    parts = []
    for name, a, b in steps:
        m = mcnemar_exact(a, b)
        parts.append(f"{name}: {m['fixed']} errors fixed, {m['broken']} introduced, p = {m['p_value']:.2g}")
    return f"Paired tests on the same {len(multi)} test criteria (exact McNemar): " + "; ".join(parts) + "."


def criterion_section(runs: Path, out: Path, data_dir: Path, target_error: float) -> tuple[str, dict]:
    need = ["dev_multi", "dev_single", "test_multi", "test_single"]
    missing = [n for n in need if not (runs / n / "records.jsonl").exists()]
    if missing:
        return f"_Criterion-level runs missing: {', '.join(missing)}_\n", {}
    rows = {n: read_jsonl(runs / n / "records.jsonl") for n in need}
    source = {"single": "single", "evaluator": "multi", "on_demand": "multi", "always": "multi"}
    cutoff = verify_cutoff(rows["dev_multi"])
    summary: dict[str, Any] = {"target_error": target_error, "verify_below": cutoff, "systems": {}}

    test_n = len(rows["test_multi"])
    hard_n = sum(r["gpt4_hard"] for r in rows["test_multi"])
    lines = [
        "## Criterion level: expert-labelled patient-criterion pairs",
        "",
        f"Test split: {test_n} criteria from patients never used for prompt design or thresholds "
        f"({hard_n} of them are GPT-4-hard: items TrialGPT's GPT-4 labelled wrong). "
        "Accuracy is 4-way (TRUE / FALSE / UNKNOWN / NOT_APPLICABLE) with a 95% Wilson interval. "
        "A *rule-out* is an unmet inclusion or a met exclusion: the decision that removes a patient from a trial.",
        "",
        "| System | Accuracy (test) | Macro-F1 | GPT-4-hard acc. | Rule-out precision | Rule-out recall | Evidence F1 | LLM calls / criterion |",
        "|---|---|---|---|---|---|---|---|",
    ]
    views_test, views_dev = {}, {}
    for key, title in SYSTEMS.items():
        vt = view(rows[f"test_{source[key]}"], key, cutoff)
        vd = view(rows[f"dev_{source[key]}"], key, cutoff)
        views_test[key], views_dev[key] = vt, vd
        k = sum(v["correct"] for v in vt)
        hard = [v for v in vt if v["hard"]]
        ev = evidence_f1([v["expert_evidence"] for v in vt], [v["evidence"] for v in vt])
        ece = expected_calibration_error([v["conf"] for v in vt], [v["correct"] for v in vt])
        calls = float(np.mean([v["calls"] for v in vt]))
        mf1 = macro_f1([v["expert"] for v in vt], [v["label"] for v in vt])
        hard_acc = accuracy([v["expert"] for v in hard], [v["label"] for v in hard])
        pred_out = [is_disqualifying(v["ctype"], v["label"]) for v in vt]
        gold_out = [is_disqualifying(v["ctype"], v["expert"]) for v in vt]
        tp = sum(p and g for p, g in zip(pred_out, gold_out))
        ro_p = tp / sum(pred_out) if sum(pred_out) else float("nan")
        ro_r = tp / sum(gold_out) if sum(gold_out) else float("nan")
        lines.append(f"| {title} | {_ci(k, len(vt))} | {mf1:.3f} | {_pct(hard_acc)} | {_pct(ro_p)} ({tp}/{sum(pred_out)}) | "
                     f"{_pct(ro_r)} ({tp}/{sum(gold_out)}) | {ev['f1']:.3f} | {calls:.2f} |")
        summary["systems"][key] = {"accuracy": k / len(vt), "macro_f1": mf1, "hard_accuracy": hard_acc,
                                   "rule_out_precision": ro_p, "rule_out_recall": ro_r, "evidence_f1": ev["f1"],
                                   "ece": ece, "calls_per_criterion": calls}
    g = rows["test_multi"]
    gk = sum(r["gpt4"] == r["expert"] for r in g)
    lines += [
        f"| _Reference: TrialGPT GPT-4 labels (annotation was anchored on these)_ | {_ci(gk, len(g))} | "
        f"{macro_f1([r['expert'] for r in g], [r['gpt4'] for r in g]):.3f} | 0.0% by construction | - | - | - | - |",
        "",
        _paired_note(rows["test_single"], rows["test_multi"]),
        "",
        f"On-demand verification calls the verifier when the evaluator's label probability is below {cutoff:.6f} "
        f"(the least certain {int(VERIFY_SHARE * 100)}% on dev).",
        "",
    ]

    # ---------------- routing
    head = " | ".join(f"≤{int(t * 100)}% target: auto-decided / test error" for t in TARGETS)
    lines += [
        "### Human-in-the-loop routing",
        "",
        "A criterion is decided automatically only if its confidence (from token logprobs) is at or above a "
        "threshold and, for verified systems, both agents agree; everything else goes to the coordinator. For each "
        "error target the threshold is chosen on dev and applied unchanged to test, so the test error is an honest "
        "estimate (95% CI in brackets).",
        "",
        f"| System | {head} |",
        "|---|" + "---|" * len(TARGETS),
    ]
    for key, title in SYSTEMS.items():
        vd, vt = views_dev[key], views_test[key]
        cells = []
        summary["systems"][key]["routing_by_target"] = {}
        for tgt in TARGETS:
            t = select_threshold([v["conf"] for v in vd], [v["correct"] for v in vd], tgt,
                                 [v["may_auto"] for v in vd])
            res = apply_threshold([v["conf"] for v in vt], [v["correct"] for v in vt], t,
                                  [v["may_auto"] for v in vt])
            lo, hi = res["auto_error_ci95"]
            cells.append("nothing qualifies on dev" if t > 1 else
                         f"{_pct(res['coverage'])} / {_pct(res['auto_error'])} [{100 * lo:.0f}-{100 * hi:.0f}]")
            summary["systems"][key]["routing_by_target"][str(tgt)] = res
            if tgt == target_error:
                summary["systems"][key]["routing"] = res
        if "routing" not in summary["systems"][key]:
            t = select_threshold([v["conf"] for v in vd], [v["correct"] for v in vd], target_error,
                                 [v["may_auto"] for v in vd])
            summary["systems"][key]["routing"] = apply_threshold(
                [v["conf"] for v in vt], [v["correct"] for v in vt], t, [v["may_auto"] for v in vt])
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    misses = [(SYSTEMS[k], tgt, res) for k in SYSTEMS
              for tgt, res in ((float(t), r) for t, r in summary["systems"][k]["routing_by_target"].items())
              if res["n_auto"] and res["auto_error"] > tgt]
    if misses:
        lines += ["", "Thresholds chosen on dev did not fully transfer to the test patients: " + "; ".join(
            f"{title.lstrip('+ ')} at the {_pct(tgt)} target ran at {_pct(res['auto_error'])}"
            for title, tgt, res in misses) + ". This shift between patient groups is why the router's error "
            "must be monitored in production on a sample of automated decisions, not trusted from launch."]

    # Decision level: in pre-screening the decision is "rule this patient out of the trial, or not".
    # Every patient who is not ruled out is still confirmed by a coordinator at the screening visit.
    lines += [
        "",
        f"**What the automated decisions get wrong, at the {_pct(target_error)} target.** Most label errors are "
        "FALSE vs UNKNOWN, which for an exclusion criterion does not change whether the patient is ruled out. "
        "The decision-changing errors are the ones that matter: an automatic rule-out of a patient the experts "
        "would keep (a missed enrolment), or an automatic pass of a criterion the experts say rules them out "
        "(caught later at the screening visit, at the cost of a wasted visit).",
        "",
        "| System | Auto-decided | Label error | Decision-changing error [95% CI] | Auto rule-outs correct | Rule-outs passed automatically |",
        "|---|---|---|---|---|---|",
    ]
    for key, title in SYSTEMS.items():
        vt = views_test[key]
        t = summary["systems"][key]["routing"]["threshold"]
        auto = [v for v in vt if v["may_auto"] and v["conf"] >= t]
        n = len(auto)
        wrong = sum(v["rule_out"] != v["gold_rule_out"] for v in auto)
        outs = [v for v in auto if v["rule_out"]]
        missed = sum(v["gold_rule_out"] and not v["rule_out"] for v in auto)
        gold_outs = sum(v["gold_rule_out"] for v in vt)
        label_err = sum(not v["correct"] for v in auto) / n if n else 0.0
        lo, hi = wilson_interval(wrong, n)
        lines.append(
            f"| {title} | {_pct(n / len(vt))} ({n}) | {_pct(label_err)} | "
            + (f"{_pct(wrong / n)} [{100 * lo:.1f}-{100 * hi:.1f}] ({wrong}) | " if n else "- | ")
            + f"{sum(v['gold_rule_out'] for v in outs)} of {len(outs)} | {missed} of {gold_outs} |")
        summary["systems"][key]["decision_routing"] = {
            "n_auto": n, "decision_errors": wrong, "auto_rule_outs": len(outs),
            "auto_rule_outs_correct": sum(v["gold_rule_out"] for v in outs), "rule_outs_passed": missed,
            "gold_rule_outs": gold_outs}
    lines += ["", f"The review queue and the trial-level workflow below use the {_pct(target_error)} target.", ""]

    # ---------------- plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, key_name, title_txt in (
        (axes[0], "correct", "Label error (4-way, vs expert)"),
        (axes[1], "decision_ok", "Decision-changing error (rule-out or not)"),
    ):
        for key, title in SYSTEMS.items():
            vt = views_test[key]
            ok = [v["correct"] if key_name == "correct" else v["rule_out"] == v["gold_rule_out"] for v in vt]
            pts = risk_coverage([v["conf"] for v in vt], ok, [v["may_auto"] for v in vt])
            pts = sorted((cov, err) for _, cov, err, k in pts if k >= 20)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=title, linewidth=1.8)
        if key_name == "correct":
            ax.axhline(target_error, color="grey", linestyle=":", linewidth=1)
        ax.set_xlabel("Coverage (share of test criteria decided automatically)")
        ax.set_ylabel("Error among auto-decided criteria")
        ax.set_title(title_txt)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, None)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Risk-coverage on held-out test (points with at least 20 auto-decided criteria)")
    fig.tight_layout()
    fig.savefig(out / "risk_coverage.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    edges = np.linspace(0, 1, 11)
    for key in ("single", "always"):
        vt = views_test[key]
        conf = np.array([v["conf"] for v in vt])
        corr = np.array([v["correct"] for v in vt], float)
        xs, ys = [], []
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            m = (conf > lo_e) & (conf <= hi_e)
            if m.sum() >= 5:
                xs.append(conf[m].mean())
                ys.append(corr[m].mean())
        ax.plot(xs, ys, marker="o", label=SYSTEMS[key])
    ax.plot([0, 1], [0, 1], color="grey", linestyle=":")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability (test)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=160)
    plt.close(fig)
    lines += ["![risk-coverage](risk_coverage.png) ![reliability](reliability.png)", ""]

    # ---------------- errors and tools
    vt = views_test["always"]
    stats = per_class([v["expert"] for v in vt], [v["label"] for v in vt])
    lines += ["### Per-label results (full multi-agent, test)", "",
              "| Expert label | Support | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for c in VERDICT_NAMES:
        s = stats[c]
        lines.append(f"| {c} | {s['support']} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} |")
    conf_pairs = Counter((v["expert"], v["label"]) for v in vt if not v["correct"]).most_common(5)
    lines += ["", "Most common confusions (expert -> system): " +
              ", ".join(f"{a} -> {b} ({n})" for (a, b), n in conf_pairs), ""]

    all_multi = rows["dev_multi"] + rows["test_multi"]
    used = [r for r in all_multi if r["tool_calls"]]
    names = Counter(c["tool"] for r in used for c in r["tool_calls"])
    agree_rate = float(np.mean([r["agree"] for r in rows["test_multi"]]))
    acc_agree = accuracy([r["expert"] for r in rows["test_multi"] if r["agree"]],
                         [r["final_label"] for r in rows["test_multi"] if r["agree"]])
    acc_dis = accuracy([r["expert"] for r in rows["test_multi"] if not r["agree"]],
                       [r["final_label"] for r in rows["test_multi"] if not r["agree"]])
    lines += [
        "### Agent behaviour",
        "",
        f"- Evaluator and verifier agree on {_pct(agree_rate)} of test criteria; accuracy is "
        f"{_pct(acc_agree)} where they agree and {_pct(acc_dis)} where they disagree, so disagreement is a strong escalation signal.",
        f"- Tool use: {len(used)} of {len(all_multi)} criteria ({_pct(len(used) / len(all_multi))}) called a tool "
        f"({', '.join(f'{k} x{v}' for k, v in names.most_common()) or 'none'}).",
        f"- Unparseable answers after repair: {sum(not r['parsed'] for r in all_multi)}; "
        f"labels whose confidence fell back from logprobs: {sum(not r['logprob_conf'] for r in all_multi)}.",
        "",
    ]
    summary.update({"agree_rate": agree_rate, "acc_when_agree": acc_agree, "acc_when_disagree": acc_dis,
                    "tool_use_rate": len(used) / len(all_multi), "test_n": test_n, "hard_n": hard_n})

    _review_queue(rows["test_multi"], views_test["always"], summary["systems"]["always"]["routing"]["threshold"],
                  data_dir, out / "review_queue.html")
    lines += ["Escalated test criteria are listed for a coordinator in `review_queue.html`.", ""]
    return "\n".join(lines), summary


def _review_queue(rows: list[dict[str, Any]], views: list[dict[str, Any]], threshold: float,
                  data_dir: Path, path: Path) -> None:
    notes = {i.item_id: i.note for i in load_criterion_items(data_dir / "criterion_annotations.parquet")}
    queue = [(r, v) for r, v in zip(rows, views) if not (v["may_auto"] and v["conf"] >= threshold)]
    queue.sort(key=lambda rv: rv[1]["conf"])
    cards = []
    for r, v in queue[:150]:
        cited = set(r["evidence"])
        sents = []
        for line in notes.get(r["item_id"], "").splitlines():
            sid = line.split(".", 1)[0]
            mark = sid.isdigit() and int(sid) in cited
            sents.append(f"<li class='{'cited' if mark else ''}'>{html.escape(line)}</li>")
        tools = "".join(f"<div class='tool'>{html.escape(c['tool'])}({html.escape(json.dumps(c['args']))}) "
                        f"&rarr; {html.escape(c['result'])}</div>" for c in r["tool_calls"])
        why = "agents disagree" if not r["agree"] else f"low confidence ({v['conf']:.2f})"
        cards.append(f"""
<section class='card'>
  <div class='head'><span class='type {r['criterion_type']}'>{r['criterion_type']}</span>
  <b>{html.escape(r['criterion'])}</b></div>
  <div class='why'>Escalated: {why} &middot; patient {html.escape(r['patient_id'])} &middot; trial {html.escape(r['trial_id'])}</div>
  <div class='grid'>
    <div><h4>Evaluator: {r['eval_label']} ({r['eval_conf']:.2f})</h4><p>{html.escape(r['reasoning'])}</p>{tools}</div>
    <div><h4>Verifier: {r['ver_label']}</h4><p>{html.escape(r['ver_issues'] or '')}</p></div>
  </div>
  <details><summary>Patient note (cited sentences highlighted)</summary><ol>{''.join(sents)}</ol></details>
  <div class='gold'>Expert label: {r['expert']}</div>
</section>""")
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Screening review queue</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1d1d1f;background:#fafafa}}
h1{{font-size:20px}} .card{{background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:14px 16px;margin:12px 0}}
.head b{{font-weight:600}} .type{{font-size:11px;text-transform:uppercase;padding:2px 6px;border-radius:4px;margin-right:6px}}
.inclusion{{background:#e6f0ff;color:#174ea6}} .exclusion{{background:#fdecea;color:#a50e0e}}
.why{{color:#666;font-size:12px;margin:6px 0}} .grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
h4{{margin:6px 0;font-size:13px}} p{{margin:4px 0}} .tool{{font:12px monospace;background:#f3f3f3;padding:4px 6px;border-radius:4px;margin-top:4px}}
ol{{padding-left:0;list-style:none}} li{{padding:2px 6px}} li.cited{{background:#fff4c2}}
.gold{{font-size:12px;color:#555;margin-top:6px}}
</style></head><body>
<h1>Coordinator review queue</h1>
<p>{len(queue)} of {len(rows)} test criteria need a human decision (showing the {min(len(queue), 150)} least certain).
Everything else was decided automatically at threshold {threshold:.3f}. The expert label is shown only for this offline evaluation.</p>
{''.join(cards)}
</body></html>"""
    path.write_text(page)


# -------------------------------------------------------------------- trial level

GOLD_NAME = {2: "ELIGIBLE", 1: "NOT_ELIGIBLE", 0: "UNRELATED"}


def _ranking(records: list[dict[str, Any]], score_key: str) -> dict[str, float]:
    by_patient: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_patient.setdefault(r["patient_id"], []).append(r)
    ndcg, p3 = [], []
    for rs in by_patient.values():
        ranked = sorted(rs, key=lambda r: -r[score_key])
        ndcg.append(ndcg_at_k([r["gold"] for r in ranked], 5))
        p3.append(precision_at_k([r["gold"] == 2 for r in ranked], 3))
    return {"ndcg@5": float(np.mean(ndcg)), "p@3": float(np.mean(p3)), "patients": len(by_patient)}


MAX_FALSE_RULE_OUT = 0.05  # at most 1 in 20 eligible patients may be ruled out without a human


def _trial_metrics(recs: list[dict[str, Any]], p_rel: list[float]) -> dict[str, float]:
    gold = [GOLD_NAME[r["gold"]] for r in recs]
    pred = [r["decision"] for r in recs]
    return {
        "accuracy": accuracy(gold, pred),
        "macro_f1": macro_f1(gold, pred, tuple(GOLD_NAME.values())),
        "auroc_eligible": auroc([r["score"] for r in recs], [r["gold"] == 2 for r in recs]),
        "auroc_relevant": auroc(p_rel, [r["gold"] > 0 for r in recs]),
        **_ranking(recs, "score"),
    }


def _multi_calls(recs: list[dict[str, Any]]) -> float:
    return float(np.mean([r["triage_calls"] + r.get("structure_calls", 0) + sum(c["calls"] for c in r["criteria"])
                          for r in recs]))


def _row(name: str, m: dict[str, float], calls: float) -> str:
    return (f"| {name} | {_pct(m['accuracy'])} | {m['macro_f1']:.3f} | {m['auroc_eligible']:.3f} | "
            f"{m['auroc_relevant']:.3f} | {m['ndcg@5']:.3f} | {m['p@3']:.3f} | {calls:.1f} |")


TRIAL_HEADER = [
    "| System | 3-way accuracy | Macro-F1 | AUROC eligible vs rest | AUROC relevant vs unrelated | NDCG@5 | P@3 | LLM calls / pair |",
    "|---|---|---|---|---|---|---|---|",
]


def _frontier(records: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """(false rule-out rate, share of checks left) for the best policy at each false rule-out level."""
    from .workflow import GRID
    pts = [simulate(records, a, b) for a in GRID for b in GRID]
    best: dict[float, float] = {}
    for p in pts:
        x = p["false_rule_out_rate"]
        best[x] = min(best.get(x, 1.0), p["review_share"])
    out, lowest = [], 1.0
    for x in sorted(best):
        lowest = min(lowest, best[x])
        out.append((x, lowest))
    return out


def _tradeoff_plot(path: Path, dev: list[dict[str, Any]], v1: list[dict[str, Any]] | None,
                   test_point: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    if v1:
        f = _frontier([dict(r, structure=None) for r in v1])
        ax.step([p[0] for p in f], [p[1] for p in f], where="post", label="Dev, v1 flat criteria", linewidth=1.8)
    f = _frontier(dev)
    ax.step([p[0] for p in f], [p[1] for p in f], where="post", label="Dev, v2 structured", linewidth=1.8)
    ax.scatter([test_point["false_rule_out_rate"]], [test_point["review_share"]], color="black", zorder=5,
               label="Test, policy chosen on dev")
    ax.axvline(MAX_FALSE_RULE_OUT, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("Eligible patients wrongly ruled out (missed enrolment)")
    ax.set_ylabel("Share of criterion checks left for the coordinator")
    ax.set_title("Automation vs missed enrolment")
    ax.set_xlim(-0.01, 0.4)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def trial_section(runs: Path, criterion_summary: dict, target_error: float) -> tuple[str, dict]:
    paths = {k: runs / k / "records.jsonl" for k in
             ("trials_dev_multi", "trials_dev_single", "trials_test_multi", "trials_test_single", "trials_dev_multi_v1")}
    if not (paths["trials_dev_multi"].exists() and paths["trials_test_multi"].exists()):
        return "_Trial-level runs missing: trials_dev_multi and trials_test_multi_\n", {}
    data = {k: read_jsonl(p) for k, p in paths.items() if p.exists()}
    dev, test = data["trials_dev_multi"], data["trials_test_multi"]
    summary: dict[str, Any] = {}
    n_crit = sum(r["n_criteria"] for r in test)
    overlap = {r["patient_id"] for r in dev} & {r["patient_id"] for r in test}
    lines = [
        "## Trial level: TREC Clinical Trials 2021 patients",
        "",
        f"Two disjoint samples of patients (overlap: {len(overlap)}). **Dev**: {len(dev)} pairs from "
        f"{len({r['patient_id'] for r in dev})} patients, used for error analysis and to choose the automation policy. "
        f"**Test**: {len(test)} pairs from {len({r['patient_id'] for r in test})} other patients, {n_crit} criteria, run once. "
        "Each patient has the same number of eligible, excluded and unrelated candidate trials.",
        "",
        "### Test results",
        "",
        *TRIAL_HEADER,
    ]
    if "trials_test_single" in data:
        single = data["trials_test_single"]
        m = _trial_metrics(single, [1 - r["dist"]["UNRELATED"] for r in single])
        summary["test_single"] = m
        lines.append(_row("Single agent (whole trial in one call)", m, float(np.mean([r["calls"] for r in single]))))
    m = _trial_metrics(test, [r["p_relevant"] for r in test])
    summary["test_multi"] = m
    lines += [_row("Multi-agent (structurer + triage + evaluator + verifier + code logic)", m, _multi_calls(test)), ""]

    # ---------------- dev ablation: what the structurer and the triage fix changed
    if "trials_dev_multi_v1" in data:
        v1 = data["trials_dev_multi_v1"]
        lines += [
            "### What error analysis on dev changed",
            "",
            "The first version split protocols on line breaks and treated every line as a mandatory criterion. Error "
            "analysis of wrongly ruled-out eligible patients on dev found three causes: lists of alternatives "
            "(\"at least one of the following:\") flattened into separate mandatory items, investigator-judgement items "
            "(consent, \"likely to complete the study\") decided automatically, and triage rejecting trials over "
            "eligibility details instead of relevance. The fix adds a Criteria Structurer agent (any-of groups, "
            "headings, judgement items; the logic itself stays in code) and narrows the triage question. "
            "Criterion-level answers are identical in both versions (served from the cache), so the difference "
            "is due to structure and triage alone.",
            "",
            *TRIAL_HEADER,
        ]
        if "trials_dev_single" in data:
            ds = data["trials_dev_single"]
            lines.append(_row("Dev: single agent", _trial_metrics(ds, [1 - r["dist"]["UNRELATED"] for r in ds]),
                              float(np.mean([r["calls"] for r in ds]))))
        for name, recs in (("Dev: multi-agent v1 (flat criteria)", v1), ("Dev: multi-agent v2 (structured)", dev)):
            lines.append(_row(name, _trial_metrics(recs, [r["p_relevant"] for r in recs]), _multi_calls(recs)))
        lines.append("")
        v1_flat = [dict(r, structure=None) for r in v1]
        summary["dev_v1_policy"] = select_policy(v1_flat, MAX_FALSE_RULE_OUT)

    # ---------------- workflow: policy chosen on dev, applied to test
    policy = select_policy(dev, MAX_FALSE_RULE_OUT)
    on_test = simulate(test, policy["tau_triage"], policy["tau_criterion"])
    summary["policy_dev"], summary["policy_test"] = policy, on_test

    _tradeoff_plot(runs / "results" / "workflow_tradeoff.png", dev, data.get("trials_dev_multi_v1"), on_test)

    def tau_txt(t: float) -> str:
        return "never" if t > 1 else f"{t:g}"

    def fro(res: dict[str, Any]) -> str:
        lo, hi = wilson_interval(res["false_rule_outs"], res["eligible_pairs"])
        return (f"{res['false_rule_outs']} of {res['eligible_pairs']} ({_pct(res['false_rule_out_rate'])}, "
                f"95% CI {100 * lo:.1f}-{100 * hi:.1f}%)")

    lines += [
        "### Redesigned coordinator workflow",
        "",
        "Today a coordinator reads every criterion of every candidate trial. In the redesigned flow a trial is ruled "
        "out automatically when triage is sure it is unrelated, or when a disqualifying unit of logic was decided "
        "automatically (both agents agree and confidence clears the threshold; an any-of group only when every "
        "alternative fails). For all other trials the coordinator reviews only escalated criteria and every "
        "judgement item. The two thresholds are chosen on dev to keep wrongly ruled-out eligible patients at or "
        f"below {_pct(MAX_FALSE_RULE_OUT)} while removing the most work, then applied unchanged to test.",
        "",
        f"Policy chosen on dev: triage auto-reject at P(unrelated) ≥ {tau_txt(policy['tau_triage'])}, "
        f"criterion automation at confidence ≥ {tau_txt(policy['tau_criterion'])} with agreement.",
        "",
        "| Measure | Dev (policy chosen here) | Test (fresh patients) |",
        "|---|---|---|",
        f"| Criterion checks left for the coordinator | {policy['criteria_reviewed']} of {policy['criteria_total']} "
        f"({_pct(policy['review_share'])}) | {on_test['criteria_reviewed']} of {on_test['criteria_total']} "
        f"({_pct(on_test['review_share'])}) |",
        f"| Trials ruled out automatically | {policy['pairs_ruled_out']} of {policy['pairs']} | "
        f"{on_test['pairs_ruled_out']} of {on_test['pairs']} |",
        f"| Ineligible or unrelated trials ruled out automatically | {policy['ineligible_ruled_out']} of "
        f"{policy['ineligible_pairs']} | {on_test['ineligible_ruled_out']} of {on_test['ineligible_pairs']} |",
        f"| Eligible patients wrongly ruled out (missed enrolment) | {fro(policy)} | {fro(on_test)} |",
        "",
        "![workflow trade-off](workflow_tradeoff.png)",
        "",
    ]
    if "dev_v1_policy" in summary:
        v1p = summary["dev_v1_policy"]
        lines += [
            f"For comparison, the best policy the flat v1 pipeline allows on dev under the same {_pct(MAX_FALSE_RULE_OUT)} "
            f"limit leaves {_pct(v1p['review_share'])} of checks to the coordinator with {v1p['false_rule_outs']} of "
            f"{v1p['eligible_pairs']} eligible patients wrongly ruled out, against {_pct(policy['review_share'])} with "
            f"{policy['false_rule_outs']} for the structured v2. The two frontiers are close at the strictest limits; "
            "v2 is clearly better when more automation is allowed (see plot).",
            "",
        ]
    return "\n".join(lines), summary


def build_report(runs: Path, data_dir: Path, target_error: float = 0.15) -> Path:
    out = runs / "results"
    out.mkdir(parents=True, exist_ok=True)
    crit_md, crit_summary = criterion_section(runs, out, data_dir, target_error)
    trial_md, trial_summary = trial_section(runs, crit_summary, target_error)
    usage = {}
    for name in ("dev_multi", "dev_single", "test_multi", "test_single", "trials_dev_multi", "trials_dev_single",
                 "trials_test_multi", "trials_test_single"):
        f = runs / name / "usage.json"
        if f.exists():
            usage[name] = json.loads(f.read_text())
    report = "\n".join(["# trialscreen results", "", crit_md, trial_md])
    (out / "report.md").write_text(report)
    (out / "summary.json").write_text(json.dumps(
        {"criterion": crit_summary, "trial": trial_summary, "usage": usage}, indent=2, default=float))
    print(report)
    return out
