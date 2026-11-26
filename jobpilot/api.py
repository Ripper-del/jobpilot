from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import service
from .config import get_settings
from .db import OutcomeRow, VacancyRow, init_db, make_engine, session_factory
from .llm import ClaudeLLM
from .rag.embeddings import get_embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    engine = make_engine(settings)
    init_db(engine)
    app.state.settings = settings
    app.state.sessions = session_factory(engine)
    app.state.embedder = get_embedder(settings)
    app.state.llm = None          # created on first use so the API starts without an API key
    yield


app = FastAPI(title="jobpilot", version="0.1.0", lifespan=lifespan)


def get_session():
    with app.state.sessions() as session:
        yield session


def get_llm() -> ClaudeLLM:
    if app.state.llm is None:
        app.state.llm = ClaudeLLM(app.state.settings)
    return app.state.llm


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/facts/index")
def index_facts(session: Session = Depends(get_session)):
    n = service.index_facts(session, app.state.embedder, app.state.settings)
    return {"indexed_chunks": n}


@app.post("/ingest")
def ingest(session: Session = Depends(get_session)):
    return {"new_vacancies": service.ingest(session)}


@app.get("/vacancies")
def list_vacancies(limit: int = 50, session: Session = Depends(get_session)):
    rows = session.execute(select(VacancyRow).order_by(VacancyRow.first_seen.desc()).limit(limit)).scalars().all()
    return [{"id": r.id, "title": r.title, "company": r.company, "source": r.source, "url": r.url} for r in rows]


@app.post("/vacancies/{vacancy_id}/process")
def process_vacancy(vacancy_id: str, session: Session = Depends(get_session), llm=Depends(get_llm)):
    try:
        outcome = service.process_vacancy(session, vacancy_id, llm, app.state.embedder, app.state.settings)
    except KeyError:
        raise HTTPException(404, "vacancy not found")
    return outcome


@app.get("/outcomes")
def list_outcomes(status: str | None = None, session: Session = Depends(get_session)):
    stmt = select(OutcomeRow).order_by(OutcomeRow.created_at.desc())
    if status:
        stmt = stmt.where(OutcomeRow.status == status)
    return [{"vacancy_id": r.vacancy_id, "status": r.status, **r.payload} for r in session.execute(stmt).scalars()]
