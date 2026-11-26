"""Market statistics from collected vacancies, with a gap analysis against your facts.

No model is involved: plain regular expressions over vacancy text, so the numbers are
reproducible and cheap. Term matching is approximate (it counts mentions, not requirements).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .models import FactChunk, Vacancy

# canonical term -> regex searched case-insensitively in title + description
TERMS: dict[str, str] = {
    "Python": r"\bpython\b", "FastAPI": r"\bfast\s?api\b", "Django": r"\bdjango\b", "Flask": r"\bflask\b",
    "DRF": r"\bdrf\b|django rest", "PostgreSQL": r"\bpostgres(ql)?\b", "SQL": r"\bsql\b",
    "MySQL": r"\bmysql\b", "MongoDB": r"\bmongo(db)?\b", "Redis": r"\bredis\b",
    "RabbitMQ": r"\brabbit\s?mq\b", "Kafka": r"\bkafka\b", "Celery": r"\bcelery\b",
    "Docker": r"\bdocker\b", "Kubernetes": r"\bkubernetes\b|\bk8s\b", "AWS": r"\baws\b",
    "GCP": r"\bgcp\b|google cloud", "Azure": r"\bazure\b", "Terraform": r"\bterraform\b",
    "CI/CD": r"\bci/?cd\b", "GitHub Actions": r"github actions", "GitLab CI": r"gitlab",
    "Git": r"\bgit\b", "Linux": r"\blinux\b", "pytest": r"\bpytest\b",
    "REST": r"\brest(ful)?\b", "GraphQL": r"\bgraphql\b", "asyncio": r"\basyncio\b|\basync\b",
    "Airflow": r"\bairflow\b", "dbt": r"\bdbt\b", "Spark": r"\bspark\b", "Pandas": r"\bpandas\b",
    "LLM": r"\bllm\b|large language", "RAG": r"\brag\b|retrieval.augmented", "LangChain": r"\blangchain\b",
    "LangGraph": r"\blanggraph\b", "OpenAI": r"\bopenai\b|\bgpt\b", "Claude": r"\bclaude\b",
    "Vector DB": r"vector (db|database|store)|pinecone|qdrant|pgvector|weaviate|chroma",
    "Prompt engineering": r"prompt", "MCP": r"\bmcp\b", "n8n": r"\bn8n\b", "ComfyUI": r"comfyui",
    "Playwright": r"\bplaywright\b", "Selenium": r"\bselenium\b", "Scraping": r"scrap|parsing|crawl",
    "Telegram": r"\btelegram\b", "React": r"\breact\b", "TypeScript": r"\btypescript\b",
    "JavaScript": r"\bjavascript\b", "Node.js": r"\bnode\.?js\b", "Tableau": r"\btableau\b",
    "Metabase": r"\bmetabase\b", "Odoo": r"\bodoo\b", "1C": r"\b1[сc]\b",
    "Machine learning": r"machine learning|\bml\b", "PyTorch": r"\bpytorch\b", "Elasticsearch": r"elasticsearch",
    "Microservices": r"microservice", "OOP": r"\boop\b", "English B2+": r"\b(b2|c1|upper.intermediate)\b",
}

_JUNIOR = re.compile(r"\b(junior|trainee|intern|entry|початківц|стажер|стажист)\b", re.IGNORECASE)
_MIDDLE = re.compile(r"\bmiddle\b|\bmid\b|\bmid-level\b", re.IGNORECASE)
_SENIOR = re.compile(r"\b(senior|lead|principal|head|architect)\b", re.IGNORECASE)
_RELEVANT = re.compile(r"python|ai\b|llm|ml\b|machine learning|data|automation|backend|qa|test|scrap|devops|"
                       r"fastapi|django|integration|rpa|n8n", re.IGNORECASE)
_YEARS = re.compile(r"(\d+(?:[.,]\d+)?)\s*\+?\s*(?:years?|роки|років|рік|р\.)", re.IGNORECASE)


def level(v: Vacancy) -> str:
    t = v.title
    if _SENIOR.search(t):
        return "senior+"
    if _JUNIOR.search(t):
        return "junior"
    if _MIDDLE.search(t):
        return "middle"
    return "unspecified"


def min_years(v: Vacancy) -> float | None:
    """Smallest 'N years' figure that appears next to 'experience' wording, else None."""
    best: list[float] = []
    for m in _YEARS.finditer(v.description):
        window = v.description[max(0, m.start() - 60): m.end() + 60].lower()
        if "experience" in window or "досвід" in window or "опыт" in window:
            try:
                n = float(m.group(1).replace(",", "."))
            except ValueError:
                continue
            if 0 < n <= 15:
                best.append(n)
    return min(best) if best else None


def is_relevant(v: Vacancy) -> bool:
    return bool(_RELEVANT.search(v.title))


def term_hits(v: Vacancy) -> set[str]:
    text = f"{v.title}\n{v.description}"
    return {name for name, rx in TERMS.items() if re.search(rx, text, re.IGNORECASE)}


def facts_status(term: str, chunks: list[FactChunk]) -> str:
    rx = re.compile(TERMS[term], re.IGNORECASE)
    states = {c.status for c in chunks if rx.search(c.text)}
    if "not_done" in states and "confirmed" in states:
        return "partly (confirmed, with limits)"
    if "not_done" in states:
        return "NOT DONE"
    if "confirmed" in states:
        return "confirmed"
    if "unknown" in states:
        return "unknown"
    return "not mentioned"


@dataclass
class Report:
    total: int
    by_source: dict[str, int]
    by_level: dict[str, int]
    focus_count: int
    focus_desc: str
    term_counts: list[tuple[str, int, float, str]]   # term, count, share, facts status
    years: dict[str, int]
    top_companies: list[tuple[str, int]]


def build_report(vacancies: list[Vacancy], chunks: list[FactChunk], top: int = 30) -> Report:
    by_source = Counter(v.source for v in vacancies)
    by_level = Counter(level(v) for v in vacancies)
    focus = [v for v in vacancies if is_relevant(v) and level(v) in ("junior", "middle", "unspecified")
             and (min_years(v) is None or min_years(v) <= 3)]
    counts: Counter[str] = Counter()
    for v in focus:
        counts.update(term_hits(v))
    n = max(len(focus), 1)
    rows = [(t, c, c / n, facts_status(t, chunks)) for t, c in counts.most_common(top)]
    yrs = Counter()
    for v in focus:
        y = min_years(v)
        yrs["not stated" if y is None else (f"{int(y)}+ years" if y >= 1 else "<1 year")] += 1
    companies = Counter(v.company for v in vacancies if v.company)
    return Report(total=len(vacancies), by_source=dict(by_source), by_level=dict(by_level),
                  focus_count=len(focus),
                  focus_desc="relevant roles (python/AI/data/automation/QA/backend), junior/middle/unspecified, "
                             "asking up to 3 years",
                  term_counts=rows, years=dict(yrs), top_companies=companies.most_common(10))


def format_report(r: Report) -> str:
    out = [f"Vacancies collected: {r.total}  (" + ", ".join(f"{k} {v}" for k, v in r.by_source.items()) + ")",
           "By title level: " + ", ".join(f"{k} {v}" for k, v in sorted(r.by_level.items())),
           f"\nFocus set: {r.focus_count} {r.focus_desc}",
           "Experience asked in the focus set: " + ", ".join(f"{k}: {v}" for k, v in sorted(r.years.items())),
           "\nMost requested terms in the focus set (mentions, not strict requirements):",
           f"{'term':20}{'count':>6}{'share':>8}   your facts"]
    for term, c, share, status in r.term_counts:
        out.append(f"{term:20}{c:>6}{share:>7.0%}   {status}")
    out.append("\nMost active companies: " + ", ".join(f"{k} ({v})" for k, v in r.top_companies))
    return "\n".join(out)
