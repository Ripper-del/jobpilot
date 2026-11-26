from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from jobpilot.db import Base, VacancyRow
from jobpilot.health import FeedRunRow, check_health, record_run
from jobpilot.liveness import Liveness, check_open, classify
from jobpilot.models import Vacancy

NOW = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    # the pgvector table cannot be created on SQLite, and health does not need it
    Base.metadata.create_all(engine, tables=[VacancyRow.__table__, FeedRunRow.__table__])
    with Session(engine) as s:
        yield s


def runs(session, per_run: list[dict[str, int]], failed_last: set[str] | None = None):
    """Record one collection run per dict, one day apart, the last one ending at NOW."""
    for i, counts in enumerate(per_run):
        ts = NOW - timedelta(days=len(per_run) - 1 - i)
        failed = (failed_last or set()) if i == len(per_run) - 1 else set()
        record_run(session, counts, failed, now=ts)


def add_vacancy(session, source="dou", age_hours=1.0):
    session.add(VacancyRow(id=f"{source}:{age_hours}", source=source, url="u", title="t",
                           first_seen=NOW - timedelta(hours=age_hours)))
    session.commit()


def kinds(alerts):
    return {(a.kind, a.subject) for a in alerts}


def test_healthy_feeds_raise_nothing(session):
    runs(session, [{"dou:Python": 20, "djinni:all": 100}] * 5)
    add_vacancy(session)
    assert check_health(session, now=NOW) == []


def test_a_source_with_no_new_vacancy_is_stale(session):
    runs(session, [{"dou:Python": 20}] * 4)
    add_vacancy(session, "dou", age_hours=100)
    add_vacancy(session, "djinni", age_hours=2)
    got = kinds(check_health(session, now=NOW, stale_hours=36))
    assert ("stale_source", "dou") in got and ("stale_source", "djinni") not in got


def test_a_failed_request_in_the_latest_run_is_reported(session):
    runs(session, [{"dou:Python": 20, "dou:QA": 10}] * 3 + [{"dou:Python": 0, "dou:QA": 10}], failed_last={"dou:Python"})
    got = kinds(check_health(session, now=NOW))
    assert ("query_failed", "dou:Python") in got
    assert ("query_dropped", "dou:Python") not in got          # a failure is not also reported as a drop


def test_a_query_that_collapses_is_reported_as_dropped(session):
    runs(session, [{"dou:Python": 20, "dou:QA": 10}] * 4 + [{"dou:Python": 1, "dou:QA": 10}])
    got = kinds(check_health(session, now=NOW))
    assert ("query_dropped", "dou:Python") in got and ("query_dropped", "dou:QA") not in got


def test_small_queries_are_not_noise(session):
    runs(session, [{"dou:Rust": 2}] * 4 + [{"dou:Rust": 0}])     # normally 2 items: below min_median
    assert ("query_dropped", "dou:Rust") not in kinds(check_health(session, now=NOW))


def test_total_coverage_drop(session):
    runs(session, [{"a": 50, "b": 50}] * 4 + [{"a": 20, "b": 10}])
    assert ("coverage_drop", "all feeds") in kinds(check_health(session, now=NOW))


def test_not_enough_history_means_no_drop_alerts(session):
    runs(session, [{"dou:Python": 20}, {"dou:Python": 0}])
    assert kinds(check_health(session, now=NOW)) == set()


# ---- liveness ---------------------------------------------------------------------------

DOU_OPEN = '<a id="relogin-link" href="#apply">Відгукнутися</a>'
DJINNI_OPEN = '<form id="apply_form"></form><button id="job_apply">Відгукнутися</button>'


@pytest.mark.parametrize("source,status,html,expected", [
    ("dou", 200, DOU_OPEN, Liveness.OPEN),
    ("djinni", 200, DJINNI_OPEN, Liveness.OPEN),
    ("dou", 404, "", Liveness.CLOSED),
    ("djinni", 410, "", Liveness.CLOSED),
    ("dou", 200, "<h1>Vacancy</h1> without the apply link", Liveness.CLOSED),
    ("djinni", 200, "<p>Вакансія закрита</p>" + DJINNI_OPEN, Liveness.CLOSED),   # explicit phrase wins
    ("dou", 403, "blocked", Liveness.UNKNOWN),
    ("dou", 503, "", Liveness.UNKNOWN),
    ("workua", 200, DOU_OPEN, Liveness.UNKNOWN),                                 # no rule for this site
])
def test_classify(source, status, html, expected):
    assert classify(source, status, html)[0] is expected


def _vac(source="dou"):
    return Vacancy(id=f"{source}:1", source=source, url="https://example.com/v", title="t")


def test_check_open_uses_the_fetcher():
    assert check_open(_vac(), lambda url: (200, DOU_OPEN))[0] is Liveness.OPEN
    assert check_open(_vac(), lambda url: (404, ""))[0] is Liveness.CLOSED


def test_a_network_error_is_unknown_not_closed():
    def boom(url):
        raise TimeoutError("slow")

    state, why = check_open(_vac(), boom)
    assert state is Liveness.UNKNOWN and why == "TimeoutError"
