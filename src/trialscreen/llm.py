"""OpenAI-compatible chat client with a response cache, a concurrency cap and token logprobs.

Every request runs at temperature 0 and is cached on disk by a hash of its parameters, so a
re-run of an experiment is free and gives identical numbers. Token logprobs are always
requested: agents turn them into label probabilities (see labels.verdict_distribution).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from openai import OpenAI

from .config import Settings


@dataclass
class TokenLogprob:
    token: str
    logprob: float
    top: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class Completion:
    text: str
    tokens: list[TokenLogprob]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    finish_reason: str | None = None
    cached: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> "Completion":
        data = json.loads(raw)
        data["tokens"] = [
            TokenLogprob(t["token"], t["logprob"], [tuple(a) for a in t["top"]]) for t in data["tokens"]
        ]
        return cls(**data)


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0  # summed over calls that reached the server

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class LLM:
    def __init__(self, settings: Settings, *, use_cache: bool = True) -> None:
        self.model = settings.model
        self.client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.timeout_s,
            max_retries=3,
        )
        self._slots = threading.BoundedSemaphore(settings.max_concurrency)
        self._lock = threading.Lock()
        self.usage = Usage()
        self._db: sqlite3.Connection | None = None
        if use_cache:
            settings.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(settings.cache_path, check_same_thread=False)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self._db.commit()

    # ------------------------------------------------------------------ cache
    def _cache_get(self, key: str) -> Completion | None:
        if self._db is None:
            return None
        with self._lock:
            row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        comp = Completion.from_json(row[0])
        comp.cached = True
        return comp

    def _cache_put(self, key: str, comp: Completion) -> None:
        if self._db is None:
            return
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", (key, comp.to_json()))
            self._db.commit()

    # ------------------------------------------------------------------- chat
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        top_logprobs: int = 10,
    ) -> Completion:
        params = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_logprobs": top_logprobs,
        }
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()

        hit = self._cache_get(key)
        if hit is not None:
            with self._lock:
                self.usage.calls += 1
                self.usage.cache_hits += 1
            return hit

        with self._slots:
            started = time.perf_counter()
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=0.0,
                logprobs=True,
                top_logprobs=top_logprobs,
                # Qwen3 "thinking" would spend the token budget before the answer.
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            latency = time.perf_counter() - started

        choice = resp.choices[0]
        tokens: list[TokenLogprob] = []
        if choice.logprobs and choice.logprobs.content:
            for tok in choice.logprobs.content:
                tokens.append(
                    TokenLogprob(tok.token, tok.logprob, [(alt.token, alt.logprob) for alt in (tok.top_logprobs or [])])
                )
        usage = resp.usage
        comp = Completion(
            text=choice.message.content or "",
            tokens=tokens,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency,
            finish_reason=choice.finish_reason,
        )
        self._cache_put(key, comp)
        with self._lock:
            self.usage.calls += 1
            self.usage.prompt_tokens += comp.prompt_tokens
            self.usage.completion_tokens += comp.completion_tokens
            self.usage.latency_s += latency
        return comp
