"""Command line entry point.

    trialscreen smoke                                   # one request: endpoint, key, logprobs
    trialscreen criteria --system multi --split all     # criterion benchmark (expert labels)
    trialscreen criteria --system single --split all    # one-call baseline
    trialscreen trials --patients 20 --per-label 3      # multi-agent patient-trial pipeline
    trialscreen trials-single --patients 20 --per-label 3
    trialscreen report                                  # tables, plots, review queue
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time

from .agents import (
    CriteriaStructurer, CriterionEvaluator, SingleCriterionAgent, SingleTrialAgent, TrialTriage, Verifier,
)
from .config import load_settings
from .data import load_criterion_items, load_trec_pairs
from .llm import LLM
from .pipeline import run_criterion_bench, run_single_trial_bench, run_trial_bench, write_jsonl
from .tools import DrugClassLookup, build_tools


def _llm_and_tools():
    settings = load_settings()
    llm = LLM(settings)
    tools = build_tools(DrugClassLookup(settings.runs_dir / "drug_class_cache.json"))
    return settings, llm, tools


def _finish(settings, llm: LLM, run: str, started: float) -> None:
    usage = llm.usage.as_dict() | {"wall_s": round(time.time() - started, 1)}
    (settings.runs_dir / run / "usage.json").write_text(json.dumps(usage, indent=2))
    print(json.dumps(usage, indent=2))


def cmd_smoke(_: argparse.Namespace) -> None:
    settings = load_settings()
    llm = LLM(settings, use_cache=False)
    comp = llm.chat([{"role": "user", "content": 'Reply with exactly this JSON: {"label": "TRUE"}'}], max_tokens=20)
    from .labels import verdict_distribution
    print(f"model={settings.model} latency={comp.latency_s:.2f}s text={comp.text!r}")
    print("label distribution:", verdict_distribution(comp.tokens))


def cmd_criteria(args: argparse.Namespace) -> None:
    settings, llm, tools = _llm_and_tools()
    items = load_criterion_items(settings.data_dir / "criterion_annotations.parquet")
    if args.split != "all":
        items = [i for i in items if i.split == args.split]
    if args.limit:
        items = random.Random(args.seed).sample(items, min(args.limit, len(items)))
    run = args.run or f"criteria_{args.system}"
    started = time.time()
    if args.system == "multi":
        rows = run_criterion_bench(items, CriterionEvaluator(llm, tools), Verifier(llm), "always",
                                   settings.max_concurrency)
    else:
        rows = run_criterion_bench(items, SingleCriterionAgent(llm), None, "never", settings.max_concurrency)
    write_jsonl(settings.runs_dir / run / "records.jsonl", rows)
    acc = sum(r["final_label"] == r["expert"] for r in rows) / len(rows)
    print(f"{run}: {len(rows)} criteria, accuracy {acc:.3f}")
    _finish(settings, llm, run, started)


def _pairs(settings, args: argparse.Namespace):
    exclude: set[str] = set()
    if args.exclude_run:
        from .pipeline import read_jsonl
        exclude = {r["patient_id"] for r in read_jsonl(settings.runs_dir / args.exclude_run / "records.jsonl")}
    return load_trec_pairs(settings.data_dir / "trec_2021" / "retrieved_trials.json",
                           args.patients, args.per_label, seed=args.seed, exclude_patients=exclude)


def cmd_trials(args: argparse.Namespace) -> None:
    settings, llm, tools = _llm_and_tools()
    pairs = _pairs(settings, args)
    n_crit = sum(len(p.trial.inclusion) + len(p.trial.exclusion) for p in pairs)
    print(f"{len(pairs)} patient-trial pairs, {n_crit} criteria", file=sys.stderr)
    run = args.run or "trials_multi"
    started = time.time()
    rows = run_trial_bench(pairs, TrialTriage(llm), CriteriaStructurer(llm), CriterionEvaluator(llm, tools),
                           Verifier(llm), settings.max_concurrency, verify=args.verify,
                           verify_below=args.verify_below)
    write_jsonl(settings.runs_dir / run / "records.jsonl", rows)
    _finish(settings, llm, run, started)


def cmd_trials_single(args: argparse.Namespace) -> None:
    settings, llm, _ = _llm_and_tools()
    pairs = _pairs(settings, args)
    run = args.run or "trials_single"
    started = time.time()
    rows = run_single_trial_bench(pairs, SingleTrialAgent(llm), settings.max_concurrency)
    write_jsonl(settings.runs_dir / run / "records.jsonl", rows)
    _finish(settings, llm, run, started)


def cmd_report(args: argparse.Namespace) -> None:
    from .config import ROOT
    from .report import build_report
    # Reporting is offline: it reads finished runs and needs no LLM endpoint.
    build_report(ROOT / "runs", ROOT / "data" / "raw", target_error=args.target_error)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="trialscreen", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("smoke", help="one request to check endpoint, key and logprobs").set_defaults(fn=cmd_smoke)

    p = sub.add_parser("criteria", help="criterion-level benchmark on expert annotations")
    p.add_argument("--system", choices=["multi", "single"], default="multi")
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", default="")
    p.set_defaults(fn=cmd_criteria)

    for name, fn, default_run in (("trials", cmd_trials, "trials_multi"),
                                  ("trials-single", cmd_trials_single, "trials_single")):
        p = sub.add_parser(name, help=f"patient-trial benchmark on TREC CT 2021 ({default_run})")
        p.add_argument("--patients", type=int, default=20)
        p.add_argument("--per-label", type=int, default=3)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--verify", choices=["always", "on_demand"], default="always")
        p.add_argument("--verify-below", type=float, default=0.9999,
                       help="with --verify on_demand: verify when evaluator confidence is below this")
        p.add_argument("--exclude-run", default="",
                       help="leave out every patient that appears in this run (keeps test disjoint from dev)")
        p.add_argument("--run", default="")
        p.set_defaults(fn=fn)

    p = sub.add_parser("report", help="build tables, plots and the review queue from finished runs")
    p.add_argument("--target-error", type=float, default=0.15)
    p.set_defaults(fn=cmd_report)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
