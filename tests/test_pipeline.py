from jobpilot.config import Settings
from jobpilot.decide import decide
from jobpilot.llm import FakeLLM
from jobpilot.models import Assessment, Requirement, Vacancy
from jobpilot.pipeline import assess, process


def vac(*reqs: str, title: str = "Python developer") -> Vacancy:
    body = "Requirements:\n" + "\n".join(f"- {r}" for r in reqs)
    return Vacancy(id="t:1", source="t", url="u", title=title, company="Acme", description=body)


def test_met_requires_a_confirmed_fact(store, embedder, settings):
    a = assess(vac("FastAPI and PostgreSQL REST APIs", "RabbitMQ message broker"), FakeLLM(), embedder, store, settings)
    by = {r.text: r for r in a.requirements}
    assert by["FastAPI and PostgreSQL REST APIs"].status == "met"
    assert by["FastAPI and PostgreSQL REST APIs"].evidence
    assert by["RabbitMQ message broker"].status == "unmet"


def test_grounding_guard_overrides_a_model_that_ignores_a_contradicting_fact(store, embedder, settings):
    """The optimistic model says "met" for everything and cites whatever was retrieved,
    but RabbitMQ is under NOT DONE and matches the requirement best."""
    a = assess(vac("RabbitMQ message broker"), FakeLLM(optimistic=True), embedder, store, settings)
    r = a.requirements[0]
    assert r.status == "unmet" and r.downgraded
    assert "NOT DONE" in r.rationale


def test_an_unknown_fact_that_matches_better_blocks_met(store, embedder, settings):
    """MySQL is listed under UNKNOWN in the facts; a confirmed PostgreSQL fact must not carry it."""
    a = assess(vac("MySQL databases"), FakeLLM(optimistic=True), embedder, store, settings)
    r = a.requirements[0]
    assert r.status == "unknown" and r.downgraded and "UNKNOWN" in r.rationale


def test_grounding_guard_rejects_a_weak_match(store, embedder):
    from jobpilot.config import Settings

    strict = Settings(embed_provider="fake", embed_dim=1024, min_evidence_score=0.99)
    a = assess(vac("FastAPI and PostgreSQL REST APIs"), FakeLLM(), embedder, store, strict)
    r = a.requirements[0]
    assert r.status == "unknown" and r.downgraded and "too weak" in r.rationale


def test_a_legitimate_met_is_not_downgraded(store, embedder, settings):
    a = assess(vac("FastAPI and PostgreSQL REST APIs"), FakeLLM(), embedder, store, settings)
    r = a.requirements[0]
    assert r.status == "met" and not r.downgraded and r.evidence


def test_three_unmet_goes_to_human_approval(store, embedder, parsed, settings):
    v = vac("RabbitMQ message broker", "Kubernetes cluster operations", "Airflow workflow orchestrator")
    out = process(v, FakeLLM(), embedder, store, parsed, settings)
    assert out.decision.action == "approve"
    assert out.status == "needs_attention" and out.letter


def test_clear_match_is_ready_for_review_not_sent(store, embedder, parsed, settings):
    out = process(vac("FastAPI REST APIs", "Docker deployment"), FakeLLM(), embedder, store, parsed, settings)
    assert out.decision.action == "auto" and out.status == "ready_for_review"
    assert out.check_ok is True and out.letter


def test_senior_roles_are_skipped_without_a_letter(store, embedder, parsed, settings):
    out = process(vac("Python", title="Senior Python"), FakeLLM(seniority="senior"), embedder, store, parsed, settings)
    assert out.status == "skipped" and out.letter == ""


def test_irrelevant_roles_are_skipped(store, embedder, parsed, settings):
    out = process(vac("Driving licence"), FakeLLM(relevant=False), embedder, store, parsed, settings)
    assert out.status == "skipped"


def _assessment(**over) -> Assessment:
    base = dict(relevant=True, seniority="junior", years_required=-1, language="en", requirements=[])
    base.update(over)
    return Assessment(**base)


def test_decide_rules():
    s = Settings()
    unmet = [Requirement(text=str(i), mandatory=True, status="unmet") for i in range(2)]
    assert decide(_assessment(requirements=unmet), s).action == "auto"
    assert decide(_assessment(requirements=unmet + [Requirement(text="x", mandatory=True, status="unknown")]), s).action == "approve"
    assert decide(_assessment(requirements=[Requirement(text="x", mandatory=False, status="unmet")] * 5), s).action == "auto"
    assert decide(_assessment(years_required=5), s).action == "hard_skip"
    assert decide(_assessment(red_flags=["unpaid"]), s).action == "approve"
