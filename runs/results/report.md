# trialscreen results

## Criterion level: expert-labelled patient-criterion pairs

Test split: 563 criteria from patients never used for prompt design or thresholds (100 of them are GPT-4-hard: items TrialGPT's GPT-4 labelled wrong). Accuracy is 4-way (TRUE / FALSE / UNKNOWN / NOT_APPLICABLE) with a 95% Wilson interval. A *rule-out* is an unmet inclusion or a met exclusion: the decision that removes a patient from a trial.

| System | Accuracy (test) | Macro-F1 | GPT-4-hard acc. | Rule-out precision | Rule-out recall | Evidence F1 | LLM calls / criterion |
|---|---|---|---|---|---|---|---|
| Single agent (1 call, no tools) | 64.5% [60.4-68.3] | 0.637 | 63.0% | 29.0% (18/62) | 78.3% (18/23) | 0.778 | 1.00 |
| Evaluator agent (tool-enabled) | 67.9% [63.9-71.6] | 0.655 | 67.0% | 29.3% (17/58) | 73.9% (17/23) | 0.809 | 1.00 |
| + Verifier on demand (least certain 30%) | 70.9% [67.0-74.5] | 0.673 | 72.0% | 35.1% (20/57) | 87.0% (20/23) | 0.809 | 1.31 |
| + Verifier always (full multi-agent) | 71.2% [67.4-74.8] | 0.673 | 72.0% | 35.1% (20/57) | 87.0% (20/23) | 0.809 | 2.00 |
| _Reference: TrialGPT GPT-4 labels (annotation was anchored on these)_ | 82.9% [79.6-85.8] | 0.785 | 0.0% by construction | - | - | - | - |

Paired tests on the same 563 test criteria (exact McNemar): single agent -> evaluator: 51 errors fixed, 32 introduced, p = 0.048; evaluator -> + verifier: 26 errors fixed, 7 introduced, p = 0.0013; single agent -> full multi-agent: 63 errors fixed, 25 introduced, p = 6.3e-05.

On-demand verification calls the verifier when the evaluator's label probability is below 0.999920 (the least certain 30% on dev).

### Human-in-the-loop routing

A criterion is decided automatically only if its confidence (from token logprobs) is at or above a threshold and, for verified systems, both agents agree; everything else goes to the coordinator. For each error target the threshold is chosen on dev and applied unchanged to test, so the test error is an honest estimate (95% CI in brackets).

| System | ≤10% target: auto-decided / test error | ≤15% target: auto-decided / test error | ≤20% target: auto-decided / test error |
|---|---|---|---|
| Single agent (1 call, no tools) | nothing qualifies on dev | nothing qualifies on dev | 42.5% / 26.8% [22-33] |
| Evaluator agent (tool-enabled) | nothing qualifies on dev | nothing qualifies on dev | 71.2% / 26.7% [23-31] |
| + Verifier on demand (least certain 30%) | nothing qualifies on dev | nothing qualifies on dev | 82.9% / 26.1% [22-30] |
| + Verifier always (full multi-agent) | nothing qualifies on dev | 53.5% / 21.9% [18-27] | 76.9% / 24.0% [20-28] |

Thresholds chosen on dev did not fully transfer to the test patients: Single agent (1 call, no tools) at the 20.0% target ran at 26.8%; Evaluator agent (tool-enabled) at the 20.0% target ran at 26.7%; Verifier on demand (least certain 30%) at the 20.0% target ran at 26.1%; Verifier always (full multi-agent) at the 15.0% target ran at 21.9%; Verifier always (full multi-agent) at the 20.0% target ran at 24.0%. This shift between patient groups is why the router's error must be monitored in production on a sample of automated decisions, not trusted from launch.

**What the automated decisions get wrong, at the 15.0% target.** Most label errors are FALSE vs UNKNOWN, which for an exclusion criterion does not change whether the patient is ruled out. The decision-changing errors are the ones that matter: an automatic rule-out of a patient the experts would keep (a missed enrolment), or an automatic pass of a criterion the experts say rules them out (caught later at the screening visit, at the cost of a wasted visit).

| System | Auto-decided | Label error | Decision-changing error [95% CI] | Auto rule-outs correct | Rule-outs passed automatically |
|---|---|---|---|---|---|
| Single agent (1 call, no tools) | 0.0% (0) | 0.0% | - | 0 of 0 | 0 of 23 |
| Evaluator agent (tool-enabled) | 0.0% (0) | 0.0% | - | 0 of 0 | 0 of 23 |
| + Verifier on demand (least certain 30%) | 0.0% (0) | 0.0% | - | 0 of 0 | 0 of 23 |
| + Verifier always (full multi-agent) | 53.5% (301) | 21.9% | 2.0% [0.9-4.3] (6) | 9 of 15 | 0 of 23 |

The review queue and the trial-level workflow below use the 15.0% target.

![risk-coverage](risk_coverage.png) ![reliability](reliability.png)

### Per-label results (full multi-agent, test)

| Expert label | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| TRUE | 87 | 0.768 | 0.874 | 0.817 |
| FALSE | 282 | 0.792 | 0.755 | 0.773 |
| UNKNOWN | 162 | 0.582 | 0.593 | 0.587 |
| NOT_APPLICABLE | 32 | 0.533 | 0.500 | 0.516 |

Most common confusions (expert -> system): FALSE -> UNKNOWN (58), UNKNOWN -> FALSE (40), UNKNOWN -> TRUE (19), NOT_APPLICABLE -> FALSE (13), TRUE -> UNKNOWN (8)

### Agent behaviour

- Evaluator and verifier agree on 76.9% of test criteria; accuracy is 76.0% where they agree and 55.4% where they disagree, so disagreement is a strong escalation signal.
- Tool use: 0 of 1015 criteria (0.0%) called a tool (none).
- Unparseable answers after repair: 0; labels whose confidence fell back from logprobs: 0.

Escalated test criteria are listed for a coordinator in `review_queue.html`.

## Trial level: TREC Clinical Trials 2021 patients

Two disjoint samples of patients (overlap: 0). **Dev**: 180 pairs from 20 patients, used for error analysis and to choose the automation policy. **Test**: 180 pairs from 20 other patients, 2101 criteria, run once. Each patient has the same number of eligible, excluded and unrelated candidate trials.

### Test results

| System | 3-way accuracy | Macro-F1 | AUROC eligible vs rest | AUROC relevant vs unrelated | NDCG@5 | P@3 | LLM calls / pair |
|---|---|---|---|---|---|---|---|
| Single agent (whole trial in one call) | 58.9% | 0.587 | 0.825 | 0.804 | 0.863 | 0.683 | 1.0 |
| Multi-agent (structurer + triage + evaluator + verifier + code logic) | 62.2% | 0.622 | 0.854 | 0.831 | 0.840 | 0.700 | 25.5 |

### What error analysis on dev changed

The first version split protocols on line breaks and treated every line as a mandatory criterion. Error analysis of wrongly ruled-out eligible patients on dev found three causes: lists of alternatives ("at least one of the following:") flattened into separate mandatory items, investigator-judgement items (consent, "likely to complete the study") decided automatically, and triage rejecting trials over eligibility details instead of relevance. The fix adds a Criteria Structurer agent (any-of groups, headings, judgement items; the logic itself stays in code) and narrows the triage question. Criterion-level answers are identical in both versions (served from the cache), so the difference is due to structure and triage alone.

| System | 3-way accuracy | Macro-F1 | AUROC eligible vs rest | AUROC relevant vs unrelated | NDCG@5 | P@3 | LLM calls / pair |
|---|---|---|---|---|---|---|---|
| Dev: single agent | 57.2% | 0.551 | 0.770 | 0.765 | 0.846 | 0.700 | 1.0 |
| Dev: multi-agent v1 (flat criteria) | 62.8% | 0.627 | 0.866 | 0.843 | 0.886 | 0.750 | 26.1 |
| Dev: multi-agent v2 (structured) | 65.0% | 0.655 | 0.867 | 0.831 | 0.882 | 0.700 | 27.1 |

### Redesigned coordinator workflow

Today a coordinator reads every criterion of every candidate trial. In the redesigned flow a trial is ruled out automatically when triage is sure it is unrelated, or when a disqualifying unit of logic was decided automatically (both agents agree and confidence clears the threshold; an any-of group only when every alternative fails). For all other trials the coordinator reviews only escalated criteria and every judgement item. The two thresholds are chosen on dev to keep wrongly ruled-out eligible patients at or below 5.0% while removing the most work, then applied unchanged to test.

Policy chosen on dev: triage auto-reject at P(unrelated) ≥ 0.99, criterion automation at confidence ≥ 0.99995 with agreement.

| Measure | Dev (policy chosen here) | Test (fresh patients) |
|---|---|---|
| Criterion checks left for the coordinator | 1054 of 2099 (50.2%) | 902 of 1949 (46.3%) |
| Trials ruled out automatically | 56 of 180 | 71 of 180 |
| Ineligible or unrelated trials ruled out automatically | 54 of 120 | 67 of 120 |
| Eligible patients wrongly ruled out (missed enrolment) | 2 of 60 (3.3%, 95% CI 0.9-11.4%) | 4 of 60 (6.7%, 95% CI 2.6-15.9%) |

![workflow trade-off](workflow_tradeoff.png)

For comparison, the best policy the flat v1 pipeline allows on dev under the same 5.0% limit leaves 52.1% of checks to the coordinator with 3 of 60 eligible patients wrongly ruled out, against 50.2% with 2 for the structured v2. The two frontiers are close at the strictest limits; v2 is clearly better when more automation is allowed (see plot).
