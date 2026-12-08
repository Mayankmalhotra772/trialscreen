# Experiment log

Decisions made during development, with the evidence for each. Everything here used the **dev** split only (21 patients, 452 criteria); the test split (32 different patients, 563 criteria) was run once, at the end, with the final configuration.

## 1. The dataset's `training` column is not a train/test split

The criterion dataset ships a boolean `training` column. Checking it against the labels:

| `training` | rows | GPT-4 label == expert label |
|---|---|---|
| True | 881 | 100.0% |
| False | 134 | 3.7% |

It marks whether GPT-4 got the item right. Using it as a test split would have meant evaluating only on GPT-4's failures. **Decision:** split by patient (stable hash, 40% dev / 60% test) and keep the column as a *GPT-4-hard* flag for a stress-test subset.

The experts labelled by reviewing GPT-4's outputs, so GPT-4's 87.3% on this set is anchored upward. It is reported as a reference only.

## 2. Server capabilities shaped the agent design

Probed before writing any agent code:

- Native tool calling: not enabled on the shared vLLM server (`"auto" tool choice requires --enable-auto-tool-choice`). **Decision:** own JSON action loop with repair, a tool budget and escalation on failure.
- Structured outputs (`json_schema`, `json_object`, `structured_outputs`): HTTP 500. **Decision:** plain-text JSON plus a robust extractor.
- Token logprobs: available. **Decision:** confidence = label-token distribution, not a self-reported number.
- Qwen3 thinking mode is on by default and spends the token budget before answering. **Decision:** `enable_thinking: false` on every call.

## 3. Prompt v1 vs v2 (v2 rejected)

Error analysis of v1 on dev: 79 of 118 errors were FALSE vs UNKNOWN, split both ways (44 / 35). The expert labels themselves are inconsistent on this boundary: "Pregnant and nursing women" is labelled UNKNOWN, while "Women who are breast feeding" and "Female volunteers who are pregnant and/or breast feeding" are labelled FALSE for comparable notes. Tuning toward that boundary would fit noise.

One pattern looked fixable: v1 predicted 33 rule-outs (unmet inclusion or met exclusion) where experts had 10. Hypothesis: the model treats an inclusion condition the note does not mention as "not met". v2 added the rule "missing evidence never rules a patient out".

| Dev, multi-agent | Accuracy | Rule-outs predicted (correct) |
|---|---|---|
| v1 | **73.9%** | 33 (8) |
| v2 | 70.1% | 31 (8) |

v2 lost 3.8 points and did not fix rule-out precision, so the hypothesis was wrong. Reading the remaining false rule-outs: most have the two agents disagreeing at about 0.5 confidence, which the router escalates, and several look like label noise (for example, a patient with drooling, muffled voice and tripod positioning, matched against an exclusion criterion that names epiglottitis, is labelled "not excluded"). **Decision:** keep v1. Its re-run reproduced every number from the response cache (908 of 908 calls).

## 4. Logprob confidence is very peaked; agreement is the useful routing signal

At temperature 0, 98% of evaluator labels have probability ≥ 0.9 and 73% have ≥ 0.9999. Ranking by evaluator confidence alone cannot reach 15% label error at any coverage on dev; the errors are made just as confidently as the correct answers. Evaluator-verifier agreement separates them: 80% accuracy where the agents agree vs 53% where they disagree. **Decisions:**

- Routing requires agreement and confidence, with thresholds selected on dev.
- On-demand verification uses a dev quantile (least certain 30%), not a fixed 0.9, which would have triggered on 2% of criteria.
- The trial-level pipeline verifies every criterion, because only the always-verified configuration has a usable routing threshold.

## 5. Report decision-level error next to label-level error

For an exclusion criterion, FALSE ("not excluded") and UNKNOWN both leave the patient in the trial pending the screening visit, so most label errors do not change the pre-screening decision. The report therefore shows, for the automatically decided criteria, both the 4-way label error and the decision-changing error (wrong rule-outs and wrongly passed rule-outs).

## 6. Trial level: error analysis on dev patients found a structure bug, not a model bug

Trial-level work uses two disjoint samples of TREC 2021 patients: 20 dev patients for error analysis and threshold choice, and 20 different test patients run once at the end.

The first trial pipeline (v1) split each protocol on line breaks and treated every line as a mandatory criterion. Its automation policy, with the threshold borrowed from the criterion-level split, wrongly ruled out 16 of 60 eligible dev pairs (27%). Reading them showed three causes:

1. **Flattened alternatives.** NCT02641015 requires "UTI and at least one of the following underlying conditions:" followed by eight alternatives. The splitter made each alternative mandatory, so any patient lacking one of them was ruled out.
2. **Judgement items decided by the model.** "Any medical or non-medical condition likely to prevent completion of trial" and "unable to provide informed consent" were auto-decided as met.
3. **Triage overreach.** Triage rejected an asthma patient from an anti-IgE asthma trial because of allergy details: an eligibility question, not a relevance one.

**Decision:** add a Criteria Structurer agent that returns any-of groups, non-criteria (headings, lead-ins, definitions) and judgement items, with the logic applied in code (an any-of group disqualifies only if every alternative fails; judgement items always go to a human). Narrow the triage question to "condition or population". Criterion-level answers are unchanged and served from the cache, so the v1-to-v2 difference is attributable to structure and triage alone.

On dev, at every threshold setting v2 makes fewer false rule-outs than v1 (for example 11 vs 20, 6 vs 11). The structurer found 55 any-of groups, 151 non-criteria and 280 judgement items in 180 protocols.

## 7. The automation threshold must be chosen for the decision it controls

Borrowing the criterion-level threshold (chosen for label accuracy) for trial-level rule-outs was what produced the 27% false rule-out rate. The trial-level policy is now chosen on dev patients for its own objective: keep wrongly ruled-out eligible patients at or below 5% and minimise the checks left to the coordinator. Logprob confidences are bunched near 1, so the threshold grid needs points like 0.99995 and 0.99998; with only 0.9999 and 0.99999 the optimum was missed.
