"""Broad collection from public RSS feeds.

Feed limits found by probing: DOU returns at most 25 items per request and ignores `page`,
Djinni returns up to about 100 per keyword. So "everything" is built from a matrix of
queries (DOU category x experience, one Djinni query per keyword) and by running the
collection regularly: the database accumulates what each run sees.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlencode

from .models import Vacancy
from .sources import USER_AGENT, djinni, dou, fetch

DOU_BASE = "https://jobs.dou.ua/vacancies/feeds/"
DJINNI_BASE = "https://djinni.co/jobs/rss/"

DOU_CATEGORIES = [
    ".NET", "AI/ML", "Analyst", "Android", "Architect", "Big Data", "Blockchain", "C++", "Data Engineer",
    "Data Science", "DBA", "DevOps", "Embedded", "ERP/CRM", "Flutter", "Front End", "Golang", "iOS/macOS",
    "Java", "No-code", "Node.js", "Other", "PHP", "Product Manager", "Project Manager", "Python", "QA",
    "React Native", "Ruby", "Rust", "Salesforce", "SAP", "Scala", "Scrum Master", "Security", "Support",
    "SysAdmin", "Technical Writer", "Unity", "Unreal Engine",
]
DOU_EXPERIENCE = ["0-1", "1-3", "3-5", "5plus"]
DJINNI_EXPERIENCE = ["no_exp", "1y", "2y", "3y", "5y", "10y"]
# A Djinni keyword that fills the feed (about 100 items) is split further by experience level.
DJINNI_FULL_FEED = 90


@dataclass
class CollectStats:
    requests: int = 0
    failed: int = 0
    seen: int = 0
    per_source: dict[str, int] = field(default_factory=dict)
    query_counts: dict[str, int] = field(default_factory=dict)   # items returned per query label
    failed_queries: set[str] = field(default_factory=set)


def dou_queries() -> list[tuple[str, str]]:
    out = [("dou:all", f"{DOU_BASE}?{urlencode({})}")]
    for cat in DOU_CATEGORIES:
        for exp in DOU_EXPERIENCE:
            out.append((f"dou:{cat}|{exp}", f"{DOU_BASE}?{urlencode({'category': cat, 'exp': exp})}"))
    return out


def djinni_keywords(xml_text: str) -> list[str]:
    channel = ET.fromstring(xml_text).find("channel")
    if channel is None:
        return []
    seen: dict[str, None] = {}
    for c in channel.findall("category"):
        if c.text and c.text.strip():
            seen.setdefault(c.text.strip(), None)
    return list(seen)


def _get(url: str, stats: CollectStats, delay: float) -> str | None:
    stats.requests += 1
    try:
        text = fetch(url)
    except Exception as exc:
        stats.failed += 1
        print(f"[collect] failed {url}: {exc}")
        text = None
    time.sleep(delay)
    return text


def collect(delay: float = 0.4, on_batch: Callable[[list[Vacancy]], None] | None = None) -> tuple[list[Vacancy], CollectStats]:
    """Fetch the whole query matrix. Returns unique vacancies with the queries that found them."""
    stats = CollectStats()
    found: dict[str, Vacancy] = {}

    def add(items: list[Vacancy], query: str) -> None:
        for v in items:
            if v.id in found:
                if query not in found[v.id].queries:
                    found[v.id].queries.append(query)
            else:
                v.queries = [query]
                found[v.id] = v
        stats.seen = len(found)
        if on_batch:
            on_batch(items)

    def run(label: str, url: str, parser) -> list[Vacancy]:
        """One query. Its item count (or failure) is recorded for the health check."""
        xml_text = _get(url, stats, delay)
        if xml_text is None:
            stats.failed_queries.add(label)
            stats.query_counts[label] = 0
            return []
        try:
            items = parser(xml_text)
        except Exception as exc:          # a feed that no longer parses counts as a failure
            print(f"[collect] cannot parse {url}: {exc}")
            stats.failed_queries.add(label)
            stats.query_counts[label] = 0
            return []
        stats.query_counts[label] = len(items)
        add(items, label)
        return items

    for label, url in dou_queries():
        run(label, url, dou.parse_feed)

    root = _get(DJINNI_BASE, stats, delay)
    if root:
        try:
            items = djinni.parse_feed(root)
            stats.query_counts["djinni:all"] = len(items)
            add(items, "djinni:all")
        except Exception as exc:
            print(f"[collect] cannot parse the Djinni root feed: {exc}")
            stats.failed_queries.add("djinni:all")
        for kw in djinni_keywords(root):
            url = f"{DJINNI_BASE}?{urlencode({'primary_keyword': kw})}"
            items = run(f"djinni:{kw}", url, djinni.parse_feed)
            if len(items) >= DJINNI_FULL_FEED:
                for exp in DJINNI_EXPERIENCE:
                    url2 = f"{DJINNI_BASE}?{urlencode({'primary_keyword': kw, 'exp_level': exp})}"
                    run(f"djinni:{kw}|{exp}", url2, djinni.parse_feed)
    else:
        stats.failed_queries.add("djinni:all")
        stats.query_counts["djinni:all"] = 0

    for v in found.values():
        stats.per_source[v.source] = stats.per_source.get(v.source, 0) + 1
    return list(found.values()), stats


__all__ = ["USER_AGENT", "CollectStats", "collect", "djinni_keywords", "dou_queries"]
