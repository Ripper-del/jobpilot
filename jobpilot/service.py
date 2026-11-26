"""Glue between the database, the sources and the pipeline. Used by the API and the CLI."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import ROOT, Settings
from .db import OutcomeRow, VacancyRow
from .liveness import Liveness, check_open
from .llm import LLM
from .models import Assessment, Decision, Outcome, Vacancy
from .pipeline import process
from .rag.chunking import ParsedFacts, parse_facts
from .rag.embeddings import Embedder
from .rag.store import PgVectorStore
from .sources import djinni, dou


def load_facts(settings: Settings) -> ParsedFacts:
    return parse_facts(settings.resolve_facts_path().read_text(encoding="utf-8"))


def index_facts(session: Session, embedder: Embedder, settings: Settings) -> int:
    parsed = load_facts(settings)
    vectors = embedder.embed([c.text for c in parsed.chunks]) if parsed.chunks else []
    PgVectorStore(session).replace_all(parsed.chunks, vectors)
    return len(parsed.chunks)


def load_feeds(path: Path | None = None) -> dict[str, list[str]]:
    return yaml.safe_load((path or ROOT / "feeds.yaml").read_text(encoding="utf-8")) or {}


def ingest(session: Session, feeds: dict[str, list[str]] | None = None) -> int:
    feeds = feeds or load_feeds()
    found: list[Vacancy] = []
    if feeds.get("dou"):
        found += dou.fetch_vacancies(feeds["dou"])
    if feeds.get("djinni"):
        found += djinni.fetch_vacancies(feeds["djinni"])
    new = 0
    for v in found:
        if session.get(VacancyRow, v.id) is None:
            session.add(VacancyRow(**v.model_dump()))
            new += 1
    session.commit()
    return new


def store_vacancies(session: Session, vacancies: list[Vacancy]) -> tuple[int, int]:
    """Insert new vacancies and merge the list of queries for known ones. Returns (new, updated)."""
    new = updated = 0
    for v in vacancies:
        row = session.get(VacancyRow, v.id)
        if row is None:
            session.add(VacancyRow(**v.model_dump()))
            new += 1
        else:
            merged = sorted(set(row.queries or []) | set(v.queries))
            if merged != sorted(row.queries or []):
                row.queries = merged
                updated += 1
    session.commit()
    return new, updated


def collect_all(session: Session, delay: float = 0.4):
    from . import health
    from .collect import collect

    vacancies, stats = collect(delay=delay)
    new, updated = store_vacancies(session, vacancies)
    health.record_run(session, stats.query_counts, stats.failed_queries)
    return new, updated, stats


def export_jsonl(session: Session, path: Path) -> int:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = session.execute(select(VacancyRow).order_by(VacancyRow.first_seen)).scalars().all()
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r.id, "source": r.source, "url": r.url, "title": r.title,
                                "company": r.company, "published": r.published, "queries": r.queries or [],
                                "description": r.description}, ensure_ascii=False) + "\n")
    return len(rows)


def load_all_vacancies(session: Session) -> list[Vacancy]:
    rows = session.execute(select(VacancyRow)).scalars().all()
    return [row_to_vacancy(r) for r in rows]


def row_to_vacancy(row: VacancyRow) -> Vacancy:
    return Vacancy(id=row.id, source=row.source, url=row.url, title=row.title, company=row.company,
                   description=row.description, published=row.published, queries=list(row.queries or []))


def closed_outcome(vacancy_id: str, reason: str) -> Outcome:
    empty = Assessment(relevant=False, seniority="unspecified", years_required=-1, language="en",
                       requirements=[], summary=reason)
    return Outcome(vacancy_id=vacancy_id, assessment=empty, decision=Decision(action="skip", reason=reason),
                   status="skipped", liveness="closed")


def process_vacancy(session: Session, vacancy_id: str, llm: LLM, embedder: Embedder,
                    settings: Settings, live_check: bool = True,
                    checker: Callable[[Vacancy], tuple[Liveness, str]] = check_open) -> Outcome:
    """Open-vacancy check first: a closed vacancy costs one page request and no model tokens."""
    row = session.get(VacancyRow, vacancy_id)
    if row is None:
        raise KeyError(vacancy_id)
    vacancy = row_to_vacancy(row)
    liveness, why = (Liveness.UNKNOWN, "not checked")
    if live_check:
        liveness, why = checker(vacancy)
    if liveness is Liveness.CLOSED:
        outcome = closed_outcome(vacancy_id, f"vacancy is closed ({why})")
    else:
        outcome = process(vacancy, llm, embedder, PgVectorStore(session), load_facts(settings), settings)
        outcome.liveness = liveness.value if live_check else "not_checked"
    existing = session.get(OutcomeRow, vacancy_id)
    payload = outcome.model_dump()
    if existing is None:
        session.add(OutcomeRow(vacancy_id=vacancy_id, status=outcome.status, payload=payload))
    else:
        existing.status, existing.payload = outcome.status, payload
    session.commit()
    return outcome


def unprocessed_ids(session: Session, limit: int) -> list[str]:
    done = select(OutcomeRow.vacancy_id)
    rows = session.execute(
        select(VacancyRow.id).where(VacancyRow.id.not_in(done)).order_by(VacancyRow.first_seen.desc()).limit(limit)
    ).all()
    return [r[0] for r in rows]
