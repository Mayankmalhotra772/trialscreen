"""Runtime settings, read from the environment.

TS_* variables win; the QWEN122B_* variables from the private env file are the fallback,
so `source qwen122b.env` is enough to run against the team's Qwen endpoint.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The inference server is shared with other researchers: hard ceiling on parallel requests.
MAX_PARALLEL_REQUESTS = 8


def _env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    max_concurrency: int = MAX_PARALLEL_REQUESTS
    timeout_s: float = 180.0
    data_dir: Path = ROOT / "data" / "raw"
    runs_dir: Path = ROOT / "runs"

    @property
    def cache_path(self) -> Path:
        return self.runs_dir / "llm_cache.sqlite"


def load_settings() -> Settings:
    base_url = _env("TS_LLM_BASE_URL", "QWEN122B_BASE_URL")
    model = _env("TS_LLM_MODEL", "QWEN122B_MODEL")
    api_key = _env("TS_LLM_API_KEY", "QWEN122B_API_KEY", default="EMPTY")
    if not base_url or not model:
        raise SystemExit(
            "No LLM endpoint configured: set TS_LLM_BASE_URL and TS_LLM_MODEL "
            "(see .env.example) or source the qwen122b env file."
        )
    requested = int(_env("TS_MAX_CONCURRENCY", default=str(MAX_PARALLEL_REQUESTS)))
    return Settings(
        base_url=base_url,
        api_key=api_key or "EMPTY",
        model=model,
        max_concurrency=max(1, min(requested, MAX_PARALLEL_REQUESTS)),
    )
