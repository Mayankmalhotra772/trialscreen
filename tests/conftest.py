from __future__ import annotations

import re
from typing import Iterator

import pytest

from trialscreen.llm import Completion, TokenLogprob


def tokenize(text: str) -> list[TokenLogprob]:
    """Crude tokenizer for tests: words, punctuation and whitespace runs, logprob 0 (certain)."""
    return [TokenLogprob(tok, 0.0, []) for tok in re.findall(r"\w+|\s+|[^\w\s]", text)]


class ScriptedLLM:
    """Stands in for LLM: returns canned replies in order and records the messages it was sent."""

    def __init__(self, replies: list[str]) -> None:
        self._replies: Iterator[str] = iter(replies)
        self.requests: list[list[dict[str, str]]] = []

    def chat(self, messages, *, max_tokens=512, top_logprobs=10) -> Completion:
        self.requests.append(messages)
        text = next(self._replies)
        return Completion(text=text, tokens=tokenize(text), prompt_tokens=10, completion_tokens=5, latency_s=0.0)


@pytest.fixture
def scripted():
    return ScriptedLLM
