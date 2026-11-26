from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: os.getenv(
        "DATABASE_URL", "postgresql+psycopg://jobpilot:jobpilot@localhost:5432/jobpilot"))
    embed_provider: str = field(default_factory=lambda: os.getenv("EMBED_PROVIDER", "ollama"))
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "nomic-embed-text"))
    embed_dim: int = field(default_factory=lambda: int(os.getenv("EMBED_DIM", "768")))
    scorer_model: str = field(default_factory=lambda: os.getenv("SCORER_MODEL", "claude-haiku-5-5"))
    writer_model: str = field(default_factory=lambda: os.getenv("WRITER_MODEL", "claude-sonnet-5-5"))
    checker_model: str = field(default_factory=lambda: os.getenv("CHECKER_MODEL", "claude-haiku-5-5"))
    facts_path: str = field(default_factory=lambda: os.getenv("FACTS_PATH", "facts.md"))
    letter_max_chars: int = field(default_factory=lambda: int(os.getenv("LETTER_MAX_CHARS", "1000")))
    # decision rules
    approval_unmet_threshold: int = 3
    count_unknown_as_unmet: bool = True
    hard_skip_seniority: tuple[str, ...] = ("senior", "lead", "principal")
    hard_skip_years_at_least: float = 4.0
    evidence_top_k: int = 3
    # Grounding guard: a cited CONFIRMED fact must be at least this similar to the requirement
    # (cosine; tune per embedding model) and must not be outscored by a NOT DONE fact.
    min_evidence_score: float = 0.2

    def resolve_facts_path(self) -> Path:
        """facts.md (private, git-ignored) wins; the published example is the fallback."""
        path = Path(self.facts_path)
        if not path.is_absolute():
            path = ROOT / path
        if path.exists():
            return path
        return ROOT / "facts.example.md"


def get_settings() -> Settings:
    return Settings()
