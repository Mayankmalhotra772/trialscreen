"""The agents. Each has one job, its own context, and returns a typed result.

- CriterionEvaluator: tool-using agent; judges one criterion against the note, cites evidence.
- Verifier: independent auditor; sees the evaluator's label and evidence, not its reasoning,
  so it cannot be talked into the same mistake.
- TrialTriage: cheap relevance gate; trials for a condition the patient does not have never
  reach criterion-level screening.
- SingleCriterionAgent / SingleTrialAgent: one-call baselines for the ablations.

The server has no native tool calling, so the evaluator runs its own JSON action loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import prompts
from .jsonio import extract_json_object
from .labels import VERDICTS, Verdict, option_distribution, parse_verdict, point_mass, verdict_distribution
from .llm import LLM, Completion
from .tools import Tool, run_tool

# When a label was parsed but its logprobs could not be located, do not let it look certain.
_FALLBACK_CONFIDENCE = 0.5
MAX_JSON_REPAIRS = 2


def _fallback_dist(label: Verdict) -> dict[Verdict, float]:
    rest = (1 - _FALLBACK_CONFIDENCE) / (len(VERDICTS) - 1)
    return {v: (_FALLBACK_CONFIDENCE if v is label else rest) for v in VERDICTS}


def _evidence_ids(raw: Any) -> list[int]:
    if not isinstance(raw, list):
        return []
    ids: list[int] = []
    for item in raw:
        try:
            ids.append(int(item))
        except (TypeError, ValueError):
            continue
    return sorted(set(ids))


@dataclass
class AgentTrace:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    def add(self, comp: Completion) -> None:
        self.calls += 1
        self.prompt_tokens += comp.prompt_tokens
        self.completion_tokens += comp.completion_tokens
        self.latency_s += 0.0 if comp.cached else comp.latency_s


def _ask_json(
    llm: LLM, messages: list[dict[str, str]], trace: AgentTrace, max_tokens: int
) -> tuple[dict[str, Any] | None, Completion]:
    """One model turn that must return a JSON object; re-asks up to MAX_JSON_REPAIRS times."""
    comp = llm.chat(messages, max_tokens=max_tokens)
    trace.add(comp)
    obj = extract_json_object(comp.text)
    repairs = 0
    while obj is None and repairs < MAX_JSON_REPAIRS:
        messages = messages + [
            {"role": "assistant", "content": comp.text},
            {"role": "user", "content": prompts.JSON_REPAIR},
        ]
        comp = llm.chat(messages, max_tokens=max_tokens)
        trace.add(comp)
        obj = extract_json_object(comp.text)
        repairs += 1
    return obj, comp


# ---------------------------------------------------------------- criterion level


@dataclass
class Assessment:
    label: Verdict | None
    dist: dict[Verdict, float]
    evidence: list[int] = field(default_factory=list)
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    parsed: bool = True
    logprob_confidence: bool = True
    trace: AgentTrace = field(default_factory=AgentTrace)

    @property
    def confidence(self) -> float:
        return max(self.dist.values()) if self.dist else 0.0


def _finalise(obj: dict[str, Any] | None, comp: Completion, trace: AgentTrace,
              tool_calls: list[dict[str, Any]] | None = None) -> Assessment:
    label = parse_verdict(obj.get("label")) if obj else None
    if label is None:
        # Unparseable answer: escalate (uniform distribution -> lowest confidence).
        return Assessment(None, {v: 1 / len(VERDICTS) for v in VERDICTS}, parsed=False,
                          logprob_confidence=False, tool_calls=tool_calls or [], trace=trace)
    dist = verdict_distribution(comp.tokens)
    from_logprobs = dist is not None and max(dist, key=dist.get) is label  # type: ignore[arg-type]
    if not from_logprobs:
        dist = _fallback_dist(label)
    return Assessment(
        label=label,
        dist=dist,  # type: ignore[arg-type]
        evidence=_evidence_ids(obj.get("evidence")),  # type: ignore[union-attr]
        reasoning=str(obj.get("reasoning", ""))[:1000],  # type: ignore[union-attr]
        tool_calls=tool_calls or [],
        logprob_confidence=from_logprobs,
        trace=trace,
    )


class CriterionEvaluator:
    def __init__(self, llm: LLM, tools: dict[str, Tool], max_tool_calls: int = 4, max_tokens: int = 400) -> None:
        self.llm = llm
        self.tools = tools
        self.max_tool_calls = max_tool_calls
        self.max_tokens = max_tokens
        tool_list = "\n".join(f"- {t.name} {t.signature}: {t.description}" for t in tools.values())
        self.system = prompts.EVALUATOR_SYSTEM.format(tool_list=tool_list)

    def assess(self, note: str, criterion_type: str, criterion: str, trial_title: str = "") -> Assessment:
        trace = AgentTrace()
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": prompts.criterion_message(note, criterion_type, criterion, trial_title)},
        ]
        tool_calls: list[dict[str, Any]] = []
        while True:
            obj, comp = _ask_json(self.llm, messages, trace, self.max_tokens)
            if obj is None or obj.get("action") != "tool":
                return _finalise(obj, comp, trace, tool_calls)
            if len(tool_calls) >= self.max_tool_calls:
                # Ignored the spent budget: no answer, so the criterion is escalated.
                return _finalise(None, comp, trace, tool_calls)
            name, args = str(obj.get("tool", "")), obj.get("args", {})
            result = run_tool(self.tools, name, args)
            tool_calls.append({"tool": name, "args": args, "result": result})
            feedback = f"TOOL_RESULT ({name}): {result}"
            if len(tool_calls) >= self.max_tool_calls:
                feedback += "\n" + prompts.TOOL_BUDGET_SPENT
            messages = messages + [
                {"role": "assistant", "content": comp.text},
                {"role": "user", "content": feedback},
            ]


class SingleCriterionAgent:
    """Baseline: one call, no tools, no verification."""

    def __init__(self, llm: LLM, max_tokens: int = 400) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def assess(self, note: str, criterion_type: str, criterion: str, trial_title: str = "") -> Assessment:
        trace = AgentTrace()
        messages = [
            {"role": "system", "content": prompts.SINGLE_CRITERION_SYSTEM},
            {"role": "user", "content": prompts.criterion_message(note, criterion_type, criterion, trial_title)},
        ]
        obj, comp = _ask_json(self.llm, messages, trace, self.max_tokens)
        return _finalise(obj, comp, trace)


@dataclass
class Review:
    label: Verdict | None
    dist: dict[Verdict, float]
    issues: str
    trace: AgentTrace


class Verifier:
    def __init__(self, llm: LLM, max_tokens: int = 250) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def review(self, note: str, criterion_type: str, criterion: str, trial_title: str,
               assessment: Assessment) -> Review:
        trace = AgentTrace()
        label = assessment.label.value if assessment.label else "UNKNOWN"
        messages = [
            {"role": "system", "content": prompts.VERIFIER_SYSTEM},
            {"role": "user", "content": prompts.verifier_message(
                note, criterion_type, criterion, trial_title, label, assessment.evidence)},
        ]
        obj, comp = _ask_json(self.llm, messages, trace, self.max_tokens)
        verdict = parse_verdict(obj.get("label")) if obj else None
        if verdict is None:
            return Review(None, {v: 1 / len(VERDICTS) for v in VERDICTS}, "unparseable", trace)
        dist = verdict_distribution(comp.tokens)
        if dist is None or max(dist, key=dist.get) is not verdict:  # type: ignore[arg-type]
            dist = _fallback_dist(verdict)
        return Review(verdict, dist, str(obj.get("issues", ""))[:500], trace)  # type: ignore[union-attr]


# -------------------------------------------------------------------- trial level

TRIAGE_OPTIONS = ("YES", "NO")
TRIAL_OPTIONS = ("ELIGIBLE", "NOT_ELIGIBLE", "UNRELATED")


@dataclass
class TriageResult:
    p_relevant: float
    reasoning: str
    trace: AgentTrace


class TrialTriage:
    def __init__(self, llm: LLM, max_tokens: int = 200) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def triage(self, note: str, title: str, conditions: list[str], summary: str) -> TriageResult:
        trace = AgentTrace()
        messages = [
            {"role": "system", "content": prompts.TRIAGE_SYSTEM},
            {"role": "user", "content": prompts.triage_message(note, title, conditions, summary)},
        ]
        obj, comp = _ask_json(self.llm, messages, trace, self.max_tokens)
        dist = option_distribution(comp.tokens, TRIAGE_OPTIONS, key="relevant")
        if dist is None:
            said = str(obj.get("relevant", "")).upper() if obj else ""
            # Unknown -> 0.5 keeps the trial in the screening path rather than dropping it.
            p = 0.75 if said.startswith("Y") else 0.25 if said.startswith("N") else 0.5
        else:
            p = dist["YES"]
        return TriageResult(p, str(obj.get("reasoning", "")) if obj else "", trace)


@dataclass
class TrialStructure:
    any_of: list[list[str]] = field(default_factory=list)  # inclusion alternatives: need >= 1 per group
    not_criteria: list[str] = field(default_factory=list)  # headings, lead-ins, definitions
    judgement: list[str] = field(default_factory=list)  # investigator / patient judgement: never automated
    parsed: bool = True
    calls: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"any_of": self.any_of, "not_criteria": self.not_criteria, "judgement": self.judgement,
                "parsed": self.parsed}


class CriteriaStructurer:
    """Recovers the protocol's logic (alternative groups, non-criteria, judgement items) from the
    flat list a line-based split produces. The LLM reads the structure; code applies it."""

    def __init__(self, llm: LLM, max_tokens: int = 400) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def structure(self, title: str, inclusion: list[str], exclusion: list[str]) -> TrialStructure:
        trace = AgentTrace()
        messages = [
            {"role": "system", "content": prompts.STRUCTURE_SYSTEM},
            {"role": "user", "content": prompts.structure_message(title, inclusion, exclusion)},
        ]
        obj, _ = _ask_json(self.llm, messages, trace, self.max_tokens)
        if obj is None:
            return TrialStructure(parsed=False, calls=trace.calls)  # flat list: every item mandatory
        valid = {f"I{i}" for i in range(1, len(inclusion) + 1)} | {f"E{i}" for i in range(1, len(exclusion) + 1)}

        def ids(raw: Any) -> list[str]:
            out = []
            for item in raw if isinstance(raw, list) else []:
                key = str(item).strip().upper()
                if key in valid and key not in out:
                    out.append(key)
            return out

        groups, used = [], set()
        for group in obj.get("any_of", []) if isinstance(obj.get("any_of"), list) else []:
            members = [i for i in ids(group) if i.startswith("I") and i not in used]
            if len(members) >= 2:
                groups.append(members)
                used.update(members)
        return TrialStructure(groups, ids(obj.get("not_criteria")), ids(obj.get("judgement")), True, trace.calls)


@dataclass
class TrialJudgement:
    dist: dict[str, float]
    reasoning: str
    trace: AgentTrace


class SingleTrialAgent:
    """Baseline: one call sees the whole trial and decides."""

    def __init__(self, llm: LLM, max_tokens: int = 500) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def judge(self, note: str, title: str, conditions: list[str], summary: str,
              inclusion: list[str], exclusion: list[str]) -> TrialJudgement:
        trace = AgentTrace()
        messages = [
            {"role": "system", "content": prompts.SINGLE_TRIAL_SYSTEM},
            {"role": "user", "content": prompts.single_trial_message(
                note, title, conditions, summary, inclusion, exclusion)},
        ]
        obj, comp = _ask_json(self.llm, messages, trace, self.max_tokens)
        dist = option_distribution(comp.tokens, TRIAL_OPTIONS, key="decision")
        if dist is None:
            said = str(obj.get("decision", "")).upper() if obj else ""
            dist = {o: (1.0 if said == o else 0.0) for o in TRIAL_OPTIONS}
            if not any(dist.values()):
                dist = {o: 1 / len(TRIAL_OPTIONS) for o in TRIAL_OPTIONS}
        return TrialJudgement(dist, str(obj.get("reasoning", "")) if obj else "", trace)


__all__ = [
    "Assessment", "AgentTrace", "CriterionEvaluator", "Review", "SingleCriterionAgent",
    "SingleTrialAgent", "TrialJudgement", "TrialTriage", "TriageResult", "Verifier",
    "point_mass", "TRIAL_OPTIONS",
]
