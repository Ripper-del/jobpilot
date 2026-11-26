"""Feed health: notice when a source quietly stops working.

A scraper that breaks usually does not crash, it just returns nothing. Every collection run
records how many items each query returned; `check_health` compares the latest run with
history and with the age of the newest vacancy. Four signals:

  stale_source    a source has produced no new vacancy for `stale_hours`
  query_failed    a request failed in the latest run
  query_dropped   a query that normally returns items returned (almost) none
  coverage_drop   the whole run saw far fewer vacancies than usual
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import Boolean, DateTime, Integer, String, func, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from .db import Base, VacancyRow


class FeedRunRow(Base):
    __tablename__ = "feed_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    label: Mapped[str] = mapped_column(String(200), index=True)
    count: Mapped[int] = mapped_column(Integer)
    ok: Mapped[bool] = mapped_column(Boolean, default=True)


@dataclass
class Alert:
    kind: str
    subject: str
    message: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.subject}: {self.message}"


def record_run(session: Session, counts: dict[str, int], failed: set[str], now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    for label, count in counts.items():
        session.add(FeedRunRow(run_ts=now, label=label, count=count, ok=label not in failed))
    session.commit()


def _runs(session: Session) -> list[datetime]:
    return list(session.execute(select(FeedRunRow.run_ts).distinct().order_by(FeedRunRow.run_ts)).scalars())


def check_health(session: Session, now: datetime | None = None, stale_hours: float = 36.0,
                 drop_ratio: float = 0.25, coverage_ratio: float = 0.5, min_history: int = 3,
                 min_median: int = 5) -> list[Alert]:
    now = now or datetime.now(UTC)
    alerts: list[Alert] = []

    # 1. stale sources
    rows = session.execute(select(VacancyRow.source, func.max(VacancyRow.first_seen)).group_by(VacancyRow.source)).all()
    for source, newest in rows:
        if newest is None:
            continue
        if newest.tzinfo is None:
            newest = newest.replace(tzinfo=UTC)
        if now - newest > timedelta(hours=stale_hours):
            hours = (now - newest).total_seconds() / 3600
            alerts.append(Alert("stale_source", source,
                                f"no new vacancy for {hours:.0f} h (limit {stale_hours:g} h): the feed may have changed"))

    runs = _runs(session)
    if not runs:
        return alerts
    last, history = runs[-1], runs[:-1]
    last_rows = session.execute(select(FeedRunRow).where(FeedRunRow.run_ts == last)).scalars().all()

    # 2. failed requests in the latest run
    for r in last_rows:
        if not r.ok:
            alerts.append(Alert("query_failed", r.label, "the request failed in the latest run"))

    # 3. a query that normally returns items and now returns almost none
    if len(history) >= min_history:
        for r in last_rows:
            if not r.ok:
                continue
            past = list(session.execute(select(FeedRunRow.count).where(
                FeedRunRow.label == r.label, FeedRunRow.run_ts.in_(history), FeedRunRow.ok.is_(True))).scalars())
            if len(past) >= min_history:
                median = statistics.median(past)
                if median >= min_median and r.count < median * drop_ratio:
                    alerts.append(Alert("query_dropped", r.label,
                                        f"returned {r.count}, usually about {median:g}: the parser or feed may be broken"))

        # 4. total coverage of the latest run
        totals = []
        for ts in history:
            totals.append(session.execute(select(func.sum(FeedRunRow.count)).where(FeedRunRow.run_ts == ts)).scalar() or 0)
        this_total = sum(r.count for r in last_rows)
        median_total = statistics.median(totals)
        if median_total > 0 and this_total < median_total * coverage_ratio:
            alerts.append(Alert("coverage_drop", "all feeds",
                                f"{this_total} items in the latest run against a usual {median_total:g}"))
    return alerts
