"""Criterion verdicts, mapping to the TrialGPT label set, and label probabilities from logprobs.

Agents answer one question per criterion: does the criterion statement hold for the patient?
That keeps one label space for inclusion and exclusion criteria. The TrialGPT/expert labels
are recovered from (criterion type, verdict).

Confidence does not come from a number the model writes about itself. It comes from the
model's token distribution at the position where it writes the label: the top-k alternatives
at that token are mapped back to verdicts and renormalised.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from enum import Enum
from typing import Sequence

from .llm import TokenLogprob


class Verdict(str, Enum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


VERDICTS: tuple[Verdict, ...] = tuple(Verdict)

_TO_TRIALGPT = {
    ("inclusion", Verdict.TRUE): "included",
    ("inclusion", Verdict.FALSE): "not included",
    ("exclusion", Verdict.TRUE): "excluded",
    ("exclusion", Verdict.FALSE): "not excluded",
}
_FROM_TRIALGPT = {
    "included": Verdict.TRUE,
    "excluded": Verdict.TRUE,
    "not included": Verdict.FALSE,
    "not excluded": Verdict.FALSE,
    "not enough information": Verdict.UNKNOWN,
    "not applicable": Verdict.NOT_APPLICABLE,
}


def to_trialgpt(criterion_type: str, verdict: Verdict) -> str:
    if verdict is Verdict.UNKNOWN:
        return "not enough information"
    if verdict is Verdict.NOT_APPLICABLE:
        return "not applicable"
    return _TO_TRIALGPT[(criterion_type, verdict)]


def from_trialgpt(label: str) -> Verdict:
    return _FROM_TRIALGPT[label.strip().lower()]


def parse_verdict(raw: object) -> Verdict | None:
    """Lenient parse of a label the model wrote ("true", "Not applicable", "N/A", ...)."""
    if not isinstance(raw, str):
        return None
    text = re.sub(r"[^A-Z/]+", "_", raw.strip().upper()).strip("_")
    if text in ("N/A", "NA"):
        return Verdict.NOT_APPLICABLE
    for verdict in VERDICTS:
        if text == verdict.value:
            return verdict
    return None


def _option_for_prefix(fragment: str, options: Sequence[str]) -> str | None:
    """Map the start of a label token ("TR", "NOT", "UNK", ...) to the one option it begins.

    Options must start with distinct letters for this to resolve single-letter tokens; every
    label set in this project is chosen that way.
    """
    match = re.match(r"[A-Z_/]+", fragment.upper())
    if not match:
        return None
    head = match.group(0)
    hits = [o for o in options if o.startswith(head) or head.startswith(o)]
    return hits[0] if len(hits) == 1 else None


def option_distribution(
    tokens: Sequence[TokenLogprob], options: Sequence[str], key: str = "label"
) -> dict[str, float] | None:
    """Probability of each option at the token where the value of `"<key>": "` begins.

    Uses the last occurrence of the key in the generated text. Returns None when the key is
    missing or no top-k alternative at that position maps to an option.
    """
    if not tokens:
        return None
    joined = "".join(t.token for t in tokens)
    matches = list(re.finditer(r'"%s"\s*:\s*"' % re.escape(key), joined))
    if not matches:
        return None
    value_start = matches[-1].end()

    pos = 0
    for tok in tokens:
        end = pos + len(tok.token)
        if end > value_start:
            prefix = joined[pos:value_start]  # part of this token before the value (e.g. a quote)
            alternatives = dict(tok.top)
            alternatives.setdefault(tok.token, tok.logprob)
            mass: dict[str, float] = defaultdict(float)
            for alt, logprob in alternatives.items():
                if not alt.startswith(prefix):
                    continue
                option = _option_for_prefix(alt[len(prefix):].lstrip(), options)
                if option is not None:
                    mass[option] += math.exp(logprob)
            total = sum(mass.values())
            if total <= 0:
                return None
            return {o: mass.get(o, 0.0) / total for o in options}
        pos = end
    return None


def verdict_distribution(tokens: Sequence[TokenLogprob], key: str = "label") -> dict[Verdict, float] | None:
    dist = option_distribution(tokens, [v.value for v in VERDICTS], key)
    if dist is None:
        return None
    return {Verdict(k): p for k, p in dist.items()}


def point_mass(verdict: Verdict) -> dict[Verdict, float]:
    return {v: (1.0 if v is verdict else 0.0) for v in VERDICTS}


def argmax(dist: dict[Verdict, float]) -> Verdict:
    return max(VERDICTS, key=lambda v: dist.get(v, 0.0))


def mix(*dists: dict[Verdict, float]) -> dict[Verdict, float]:
    """Equal-weight mixture of verdict distributions."""
    return {v: sum(d.get(v, 0.0) for d in dists) / len(dists) for v in VERDICTS}
