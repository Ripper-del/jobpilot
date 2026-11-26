from pathlib import Path

import pytest

from jobpilot.config import ROOT, Settings
from jobpilot.rag.chunking import parse_facts
from jobpilot.rag.embeddings import FakeEmbedder
from jobpilot.rag.store import InMemoryStore

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings() -> Settings:
    return Settings(embed_provider="fake", embed_dim=1024)


@pytest.fixture
def parsed():
    return parse_facts((ROOT / "facts.example.md").read_text(encoding="utf-8"))


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(1024)


@pytest.fixture
def store(parsed, embedder) -> InMemoryStore:
    s = InMemoryStore()
    s.replace_all(parsed.chunks, embedder.embed([c.text for c in parsed.chunks]))
    return s
