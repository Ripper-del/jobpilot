from pathlib import Path

from jobpilot.analytics import build_report, facts_status, is_relevant, level, min_years, term_hits
from jobpilot.collect import djinni_keywords, dou_queries
from jobpilot.models import Vacancy

FIX = Path(__file__).parent / "fixtures"


def vac(title="Python developer", desc="", company="Acme", id="t:1") -> Vacancy:
    return Vacancy(id=id, source="t", url="u", title=title, company=company, description=desc)


def test_dou_matrix_covers_every_category_and_experience_once():
    queries = dou_queries()
    labels = [q[0] for q in queries]
    assert len(labels) == len(set(labels))
    assert "dou:Python|0-1" in labels and "dou:QA|5plus" in labels and "dou:all" in labels
    assert any("category=AI%2FML" in url for _, url in queries)


def test_djinni_keywords_come_from_the_channel_categories():
    xml = ("<rss><channel><category>Python</category><category> </category>"
           "<category>AI/ML</category><category>Python</category></channel></rss>")
    assert djinni_keywords(xml) == ["Python", "AI/ML"]


def test_level_from_title():
    assert level(vac("Senior Python Engineer")) == "senior+"
    assert level(vac("Junior AI Builder")) == "junior"
    assert level(vac("Middle Python Developer")) == "middle"
    assert level(vac("Python Developer")) == "unspecified"


def test_min_years_only_counts_experience_wording():
    assert min_years(vac(desc="We need 2+ years of experience with Python")) == 2
    assert min_years(vac(desc="Founded 12 years ago. 3 years of commercial experience required")) == 3
    assert min_years(vac(desc="We have 5 years of history and a great team")) is None


def test_term_hits_and_relevance():
    hits = term_hits(vac(desc="FastAPI, PostgreSQL, Docker and Kubernetes; RabbitMQ is a plus"))
    assert {"FastAPI", "PostgreSQL", "Docker", "Kubernetes", "RabbitMQ", "Python"} <= hits
    assert is_relevant(vac("Python developer")) and not is_relevant(vac("Sales manager"))


def test_gap_analysis_uses_facts_status(parsed):
    assert facts_status("RabbitMQ", parsed.chunks) == "NOT DONE"
    assert facts_status("FastAPI", parsed.chunks) == "confirmed"
    assert facts_status("TypeScript", parsed.chunks) == "unknown"
    assert facts_status("Tableau", parsed.chunks) == "not mentioned"
    # Kubernetes only appears under NOT DONE in the example facts; Python is confirmed and also
    # mentioned in a NOT DONE limit ("2+ years of commercial Python"), so it is "partly".
    assert facts_status("Kubernetes", parsed.chunks) == "NOT DONE"
    assert facts_status("Python", parsed.chunks).startswith("partly")


def test_report_counts_terms_in_the_focus_set(parsed):
    vacancies = [
        vac("Junior Python Developer", "FastAPI, Docker. 1 year of experience", id="t:1"),
        vac("Middle Python Developer", "FastAPI, Kubernetes", id="t:2"),
        vac("Senior Python Developer", "FastAPI, Kubernetes, 7 years of experience", id="t:3"),
        vac("Sales manager", "talk to clients", id="t:4"),
    ]
    r = build_report(vacancies, parsed.chunks)
    assert r.total == 4 and r.focus_count == 2          # senior and sales are outside the focus set
    counts = {t: c for t, c, _, _ in r.term_counts}
    assert counts["FastAPI"] == 2 and counts["Kubernetes"] == 1
