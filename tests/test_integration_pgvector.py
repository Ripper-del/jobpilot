"""Runs against a real PostgreSQL with pgvector (docker compose up -d db).

It uses its own database, `jobpilot_test`, created on the fly, so your working data in the
`jobpilot` database is never touched. Skipped automatically when PostgreSQL is not reachable."""
import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from jobpilot import service
from jobpilot.config import Settings
from jobpilot.db import Base, VacancyRow, init_db, make_engine, session_factory
from jobpilot.llm import FakeLLM
from jobpilot.models import Vacancy
from jobpilot.rag.embeddings import FakeEmbedder
from jobpilot.rag.store import PgVectorStore

pytestmark = pytest.mark.integration

BASE_URL = make_url(os.getenv("DATABASE_URL", "postgresql+psycopg://jobpilot:jobpilot@localhost:5432/jobpilot"))
TEST_DB = "jobpilot_test"


@pytest.fixture
def db():
    admin = create_engine(BASE_URL.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as c:
            exists = c.execute(text("SELECT 1 FROM pg_database WHERE datname=:n"), {"n": TEST_DB}).scalar()
            if not exists:
                c.execute(text(f'CREATE DATABASE "{TEST_DB}"'))
    except Exception:
        pytest.skip("PostgreSQL is not reachable")
    settings = Settings(database_url=BASE_URL.set(database=TEST_DB).render_as_string(hide_password=False),
                        embed_provider="fake", embed_dim=int(os.getenv("EMBED_DIM", "768")))
    engine = make_engine(settings)
    init_db(engine)
    with session_factory(engine)() as session:
        yield settings, session
    Base.metadata.drop_all(engine)


def test_facts_are_indexed_and_found_by_cosine_search(db):
    settings, session = db
    embedder = FakeEmbedder(settings.embed_dim)
    assert service.index_facts(session, embedder, settings) > 5
    hit = PgVectorStore(session).search(embedder.embed(["RabbitMQ message broker"])[0], 1)[0]
    assert hit.chunk.status == "not_done" and "RabbitMQ" in hit.chunk.text
    assert 0.0 < hit.score <= 1.0


def test_end_to_end_process_is_stored(db):
    settings, session = db
    embedder = FakeEmbedder(settings.embed_dim)
    service.index_facts(session, embedder, settings)
    v = Vacancy(id="t:1", source="t", url="u", title="Python dev", company="Acme",
                description="Requirements:\n- FastAPI REST APIs\n- Docker deployment")
    session.add(VacancyRow(**v.model_dump()))
    session.commit()
    out = service.process_vacancy(session, "t:1", FakeLLM(), embedder, settings, live_check=False)
    assert out.status == "ready_for_review"
    assert service.unprocessed_ids(session, 10) == []


class ExplodingLLM(FakeLLM):
    """Any model call fails: proves a closed vacancy costs no tokens."""

    def extract(self, v):
        raise AssertionError("the model must not be called for a closed vacancy")


def _store_vacancy(session, vid="t:9"):
    v = Vacancy(id=vid, source="dou", url="https://example.com/v", title="Python dev", company="Acme",
                description="Requirements:\n- FastAPI REST APIs\n- Docker deployment")
    session.add(VacancyRow(**v.model_dump()))
    session.commit()


def test_a_closed_vacancy_is_skipped_without_a_model_call(db):
    from jobpilot.liveness import Liveness

    settings, session = db
    embedder = FakeEmbedder(settings.embed_dim)
    service.index_facts(session, embedder, settings)
    _store_vacancy(session)
    out = service.process_vacancy(session, "t:9", ExplodingLLM(), embedder, settings,
                                  checker=lambda v: (Liveness.CLOSED, "HTTP 404"))
    assert out.status == "skipped" and out.liveness == "closed" and "closed" in out.decision.reason


def test_an_open_or_unknown_vacancy_is_processed_and_the_state_is_recorded(db):
    from jobpilot.liveness import Liveness

    settings, session = db
    embedder = FakeEmbedder(settings.embed_dim)
    service.index_facts(session, embedder, settings)
    _store_vacancy(session, "t:10")
    out = service.process_vacancy(session, "t:10", FakeLLM(), embedder, settings,
                                  checker=lambda v: (Liveness.UNKNOWN, "HTTP 403"))
    assert out.status == "ready_for_review" and out.liveness == "unknown"
