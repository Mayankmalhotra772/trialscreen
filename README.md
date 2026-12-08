# trialscreen: multi-agent clinical trial pre-screening with evidence-based human oversight

Patient recruitment is one of the most common reasons clinical trials run late. Before a patient can be offered a trial, a research coordinator reads the patient's record against every inclusion and exclusion criterion of every candidate trial. The work is slow and repetitive, and most of it is not hard: most criteria are clearly met or clearly not met.

`trialscreen` redesigns that workflow around agents and a human, rather than automating the old steps one by one:

- **Agents** recover each protocol's logic, assess every criterion against the patient note with cited evidence, and audit each other.
- **Code** applies the protocol logic, so every decision traces back to the criteria that caused it.
- **A router** decides which decisions run with the human *on* the loop (automatic, auditable) and which go to the human *in* the loop (the coordinator's review queue). Its thresholds are **chosen on development patients for the decision they control, then tested on patients the system has never seen**.

All numbers below come from held-out test patients. Full tables: [`runs/results/report.md`](runs/results/report.md). The development decisions, including the ones that did not work: [`EXPERIMENTS.md`](EXPERIMENTS.md).

## Results

### Criterion level: 563 expert-labelled criteria from 32 held-out patients

| System | Accuracy [95% CI] | GPT-4-hard items | Rule-out recall | Evidence F1 | LLM calls / criterion |
|---|---|---|---|---|---|
| Single agent (one call) | 64.5% [60.4-68.3] | 63.0% | 78.3% | 0.778 | 1.00 |
| Evaluator agent | 67.9% [63.9-71.6] | 67.0% | 73.9% | 0.809 | 1.00 |
| + verifier on the least certain 30% | 70.9% [67.0-74.5] | 72.0% | 87.0% | 0.809 | 1.31 |
| **+ verifier on every criterion** | **71.2% [67.4-74.8]** | **72.0%** | **87.0%** | **0.809** | 2.00 |

- The full system fixes 63 of the single agent's errors and introduces 25 (paired exact McNemar test, p = 6.3e-05). The verifier step alone fixes 26 and introduces 7 (p = 0.0013).
- On the 100 *GPT-4-hard* test items (where TrialGPT's GPT-4 was wrong) the system is right 72% of the time.
- Verifying only the least certain 30% keeps almost all of the gain at 35% fewer calls.
- **Human-in-the-loop routing.** A criterion is decided automatically only if both agents agree and confidence clears a threshold chosen on dev patients. On test, **54% of criteria are decided automatically with a 2.0% decision-changing error** [0.9-4.3%], and none of the 23 criteria that truly rule a patient out are passed automatically. The 4-way label error on those criteria is 21.9%, above the 15% the dev threshold targeted. Most of it is FALSE vs UNKNOWN on exclusion criteria, which does not change whether the patient is ruled out (see [Limitations](#limitations)).

### Trial level: 180 patient-trial pairs from 20 fresh TREC 2021 patients

| System | 3-way accuracy | AUROC eligible vs rest | AUROC relevant vs unrelated | NDCG@5 | LLM calls / pair |
|---|---|---|---|---|---|
| Single agent (whole trial in one call) | 58.9% | 0.825 | 0.804 | **0.863** | 1.0 |
| **Multi-agent pipeline** | **62.2%** | **0.854** | **0.831** | 0.840 | 25.5 |

**Redesigned coordinator workflow, simulated on the same test pairs.** Policy chosen on 20 *other* dev patients for at most 5% missed enrolment:

| | Today | Redesigned (test) |
|---|---|---|
| Criterion checks read by the coordinator | 1,949 (100%) | **902 (46.3%)** |
| Ineligible or unrelated trials removed before a human looks | 0 of 120 | **67 of 120** |
| Eligible patients wrongly ruled out (missed enrolment) | 0 of 60 | 4 of 60 (6.7%, 95% CI 2.6-15.9%) |

The missed-enrolment rate came in slightly above the 5% set on dev, the second time in this project that a dev threshold drifted on new patients. That is why this would ship with production monitoring (audit a sample of automatic rule-outs every week), not as a fire-and-forget threshold.

![risk-coverage](runs/results/risk_coverage.png)
![workflow trade-off](runs/results/workflow_tradeoff.png)

## Architecture

```
 trial criteria ──► [Criteria Structurer agent]  any-of groups · headings · judgement items
                          │
 patient note ──┬──► [Triage agent]  does the patient have the condition the trial studies?
                │         │
                └──► one task per criterion, in parallel
                          ▼
              [Criterion Evaluator agent]  label + cited sentence ids + logprob confidence
                 │  tools: calc · convert_units · drug_class (NLM RxClass)
                 ▼
              [Verifier agent]  independent audit: sees label + evidence, NOT the reasoning
                 ▼
              combine (code): mixture of both label distributions + agreement flag
                 ▼
              protocol logic (code): unmet mandatory inclusion, all alternatives of an any-of
                 │                    group unmet, or a met exclusion ⇒ not eligible;
                 │                    judgement items never decided automatically
                 ▼
              [Router] rule out automatically only if triage is sure the trial is unrelated, or a
                       disqualifying unit was decided with agreement and confidence ≥ τ;
                       otherwise ──► coordinator review queue (runs/results/review_queue.html)
```

| Component | Kind | Why it is separate |
|---|---|---|
| Criteria Structurer | LLM agent, 1 call per protocol | Protocols are lists of alternatives, headings and judgement calls, not flat lists. Splitting on line breaks turned "at least one of the following" into mandatory items and was the main cause of wrongly ruled-out patients on dev. |
| Triage | LLM agent, 1 call per trial | Unrelated trials are a third of candidates; screening them criterion by criterion wastes most of the budget. |
| Criterion Evaluator | Tool-using LLM agent | One criterion per call keeps context small and evidence citations precise. |
| Verifier | LLM agent | An auditor that never sees the evaluator's reasoning cannot be talked into the same mistake. Agreement is the strongest routing signal found: 76% accuracy where the agents agree vs 55% where they disagree. |
| Combine, protocol logic | Code | The inclusion/exclusion logic is fixed by the protocol, so it is deterministic and auditable. |
| Router | Code + thresholds chosen on dev | Where the human stays in the loop is set from measured error, for the decision being automated. |

## Design decisions

- **Confidence from token logprobs, not self-reported numbers.** The label is the last field of each agent's JSON; the top-10 alternatives at that token are mapped back to labels and renormalised (`labels.option_distribution`). At temperature 0 these are bunched near 1 (73% of labels ≥ 0.9999), so thresholds live at 0.9999-0.99998 and the grid must be fine there.
- **Thresholds are set per decision.** A threshold chosen for criterion-level label accuracy and reused for trial rule-outs wrongly ruled out 27% of eligible dev patients. Choosing it for the rule-out decision itself brought that to 5% on the same patients, and 3.3% once the structured protocol logic was added.
- **Own tool loop.** The shared vLLM server has no tool-call parser and its structured-output mode returns HTTP 500, so agents speak a small JSON action protocol with repair, a tool budget and a hard stop. Any failure escalates to a human; it never becomes a silent default.
- **Free ablations.** The evaluator's output is identical with or without the verifier, so evaluator-only and on-demand results are derived from the always-verified run, and the v1-to-v2 trial comparison reuses every criterion answer from the cache.
- **Shared-server etiquette and reproducibility.** At most 8 requests in flight (hard cap), temperature 0, and a SQLite response cache: re-running the dev benchmark reproduced every number from cache (908 of 908 calls).

## Limitations

- **Label noise at the FALSE/UNKNOWN boundary.** The expert labels were made by reviewing GPT-4's output, so GPT-4's 82.9% on the test split is anchored upward and is shown only as a reference. The boundary between "not met" and "not enough information" is inconsistent in the labels themselves: "Pregnant and nursing women" is labelled UNKNOWN while "Women who are breast feeding" is labelled FALSE for comparable notes. A prompt revision aimed at this boundary lowered dev accuracy by 3.8 points and was rejected ([`EXPERIMENTS.md`](EXPERIMENTS.md) §3).
- **The tools were never called.** On these benchmarks the evaluator never judged it needed arithmetic, unit conversion or a drug-class lookup, so the gain from single agent to evaluator (p = 0.048) comes from the evaluator's prompt format, not from tools.
- **Small trial-level samples.** 60 eligible test pairs give a wide interval on missed enrolment (2.6-15.9%). TREC patients are short synthetic case descriptions, not full health records, and candidate trials come from TrialGPT's retrieval rather than a retrieval stage built here.
- **Ranking.** NDCG@5 on test is lower than the single-agent baseline (0.840 vs 0.863), even though the multi-agent pipeline is better on both AUROCs.
- **Cost.** About 26 LLM calls per patient-trial pair vs 1 for the single call. Distilling the evaluator into a small fine-tuned model is the obvious next step.

## Data

- **Criterion level:** [ncbi/TrialGPT-Criterion-Annotations](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations): 1,015 patient-criterion pairs with expert labels and expert evidence sentences (TrialGPT, Jin et al., *Nature Communications* 2024). Its `training` column is **not** a train/test split: it is True exactly where GPT-4 matched the experts (881 rows). It is used here as a *GPT-4-hard* flag, and the dev/test split is made **by patient** (21 dev patients / 32 test patients), so no note appears in both.
- **Trial level:** TREC Clinical Trials 2021 patients with candidate trials labelled eligible / excluded / not relevant (TrialGPT's `retrieved_trials.json`), stratified to 3 of each per patient, with two disjoint 20-patient samples for dev and test.

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
bash scripts/fetch_data.sh    # public data: TREC CT 2021 (via TrialGPT) + expert criterion labels (Hugging Face)
export TS_LLM_BASE_URL=... TS_LLM_API_KEY=... TS_LLM_MODEL=...   # any OpenAI-compatible endpoint

trialscreen smoke
trialscreen criteria --system multi  --split dev  --run dev_multi
trialscreen criteria --system single --split dev  --run dev_single
trialscreen criteria --system multi  --split test --run test_multi
trialscreen criteria --system single --split test --run test_single
trialscreen trials        --patients 20 --per-label 3 --run trials_dev_multi
trialscreen trials-single --patients 20 --per-label 3 --run trials_dev_single
trialscreen trials        --patients 20 --per-label 3 --exclude-run trials_dev_multi --run trials_test_multi
trialscreen trials-single --patients 20 --per-label 3 --exclude-run trials_dev_multi --run trials_test_single
trialscreen report        # -> runs/results/: report.md, summary.json, plots, review_queue.html
python -m pytest -q       # 57 unit tests with a scripted fake LLM, no network
```

## Layout

```
src/trialscreen/
  agents.py     structurer, triage, evaluator (tool loop), verifier, single-call baselines
  prompts.py    every prompt; label rules follow TrialGPT's annotation conventions
  tools.py      calc (AST-safe), convert_units, drug_class (NLM RxClass, cached)
  labels.py     verdicts, TrialGPT label mapping, label probabilities from logprobs
  pipeline.py   orchestration, parallel task queues, combine
  aggregate.py  protocol logic in code: any-of groups, judgement items, probabilistic trial score
  workflow.py   coordinator workflow simulation, policy selection under a missed-enrolment limit
  metrics.py    accuracy, macro-F1, evidence F1, McNemar, ECE, risk-coverage, NDCG, AUROC
  report.py     tables, plots, coordinator review queue
  llm.py        OpenAI-compatible client: response cache, concurrency cap, logprobs
tests/          unit tests with a scripted fake LLM
EXPERIMENTS.md  what was tried, what failed, and why each decision was made
```
