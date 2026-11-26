"""Is the vacancy still open? One cheap page request before any model call or letter.

Rules (checked against live pages of DOU and Djinni):
  HTTP 404 / 410                                   -> closed
  HTTP 200 and the apply control is on the page    -> open
  HTTP 200 and no apply control                    -> closed (the page is there, the vacancy is not live)
  anything else (timeout, 403, 5xx, unknown site)  -> unknown: never treated as closed, so a
                                                      flaky network does not throw vacancies away

Known limit: I could not observe a real closed page of either site (all vacancies in the feeds
were still active), so "closed" rests on the 404 case and on the missing apply control. The
phrase list is a best-effort addition and is unverified.
"""
from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

import httpx

from .models import Vacancy
from .sources import USER_AGENT

APPLY_MARKERS = {
    "dou": ('id="relogin-link"', "Відгукнутися"),
    "djinni": ('id="apply_form"', 'id="job_apply"', "js-inbox-toggle-reply-form"),
}
CLOSED_PHRASES = ("вакансія закрита", "вакансію закрито", "вакансія неактуальна", "вакансія в архіві",
                  "no longer accepting applications")


class Liveness(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


Fetcher = Callable[[str], tuple[int, str]]


def fetch_page(url: str) -> tuple[int, str]:
    with httpx.Client(timeout=20, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        r = client.get(url)
        return r.status_code, r.text


def classify(source: str, status: int, html: str) -> tuple[Liveness, str]:
    if status in (404, 410):
        return Liveness.CLOSED, f"HTTP {status}"
    if status != 200:
        return Liveness.UNKNOWN, f"HTTP {status}"
    markers = APPLY_MARKERS.get(source)
    if markers is None:
        return Liveness.UNKNOWN, f"no rule for source '{source}'"
    low = html.lower()
    if any(p in low for p in CLOSED_PHRASES):
        return Liveness.CLOSED, "page says the vacancy is closed"
    if any(m in html for m in markers):
        return Liveness.OPEN, "apply control found"
    return Liveness.CLOSED, "page loads but has no apply control"


def check_open(v: Vacancy, fetcher: Fetcher = fetch_page) -> tuple[Liveness, str]:
    try:
        status, html = fetcher(v.url)
    except Exception as exc:    # network trouble must not discard a vacancy
        return Liveness.UNKNOWN, f"{type(exc).__name__}"
    return classify(v.source, status, html)
