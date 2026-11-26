from __future__ import annotations

import html
import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from ..models import Vacancy

USER_AGENT = "jobpilot/0.1 (+personal job-search tool; RSS only)"


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</h\d>", "\n", raw)
    raw = re.sub(r"(?i)<li[^>]*>", "- ", raw)
    raw = re.sub(r"<[^>]+>", "", raw)
    raw = html.unescape(raw).replace("\xa0", " ")
    raw = re.sub(r"[ \t]+", " ", raw)
    return re.sub(r"\n{3,}", "\n\n", raw).strip()


def parse_published(text: str) -> str:
    if not text:
        return ""
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def fetch(url: str) -> str:
    with httpx.Client(timeout=25, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.text


def fetch_all(feeds: Iterable[str], parser: Callable[[str], list[Vacancy]]) -> list[Vacancy]:
    found: dict[str, Vacancy] = {}
    for url in feeds:
        try:
            for v in parser(fetch(url)):
                found.setdefault(v.id, v)
        except Exception as exc:  # one broken feed must not stop the others
            print(f"[source] feed failed {url}: {exc}")
    return list(found.values())
