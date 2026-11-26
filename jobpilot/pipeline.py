"""vacancy -> requirements -> retrieved evidence -> verdicts -> grounding guard -> decision -> letter -> check.

Nothing here sends anything anywhere. The result is a draft for a human to approve.
"""
from __future__ import annotations

from .config import Settings
from .decide import decide
from .llm import LLM
from .models import Assessment, Hit, Outcome, Requirement, Vacancy
from .rag.chunking import ParsedFacts
from .rag.embeddings import Embedder
from .rag.store import VectorStore


def _grounded(hits: list[Hit], cited: set[int], settings: Settings) -> tuple[str, str]:
    """Grounding guard for a verdict of "met". The model may claim a requirement is met only when:
      1. it cites a retrieved CONFIRMED fact,
      2. that fact is close enough to the requirement (min_evidence_score),
      3. no NOT DONE fact and no UNKNOWN fact is at least as close (a contradiction, or a fact the
         candidate marked as unproven, wins over a weak match).
    Returns the status to keep ("met"), or "unmet" / "unknown" with a reason."""
    confirmed = [h for h in hits if h.chunk.id in cited and h.chunk.status == "confirmed"]
    if not confirmed:
        return "unknown", "no confirmed fact was cited"
    best = max(h.score for h in confirmed)
    rivals = [h for h in hits if h.chunk.status != "confirmed" and h.score >= best]
    if any(h.chunk.status == "not_done" for h in rivals):
        return "unmet", "a NOT DONE fact matches this requirement at least as well"
    if rivals:
        return "unknown", "an UNKNOWN fact matches this requirement at least as well"
    if best < settings.min_evidence_score:
        return "unknown", f"the cited fact is too weak a match ({best:.2f})"
    return "met", ""


def assess(v: Vacancy, llm: LLM, embedder: Embedder, store: VectorStore, settings: Settings) -> Assessment:
    ex = llm.extract(v)
    reqs = ex.requirements
    evidence: dict[int, list[Hit]] = {}
    if reqs:
        vectors = embedder.embed([r.text for r in reqs])
        for i, vec in enumerate(vectors):
            evidence[i] = store.search(vec, settings.evidence_top_k)
    verdicts = {vd.index: vd for vd in llm.judge(reqs, evidence)} if reqs else {}

    out: list[Requirement] = []
    for i, r in enumerate(reqs):
        vd = verdicts.get(i)
        status = vd.status if vd else "unknown"
        rationale = vd.rationale if vd else "no verdict returned"
        cited = {c for c in (vd.evidence_ids if vd else [])}
        hit_list = evidence.get(i, [])
        hits = {h.chunk.id: h.chunk for h in hit_list}
        downgraded = False
        if status == "met":
            status, why = _grounded(hit_list, cited, settings)
            if status != "met":
                downgraded = True
                rationale = f"downgraded: {why}. {rationale}"
        quotes = [hits[cid].text for cid in cited if cid in hits]
        out.append(Requirement(text=r.text, mandatory=r.mandatory, status=status,
                               evidence=quotes, rationale=rationale, downgraded=downgraded))
    return Assessment(relevant=ex.relevant, seniority=ex.seniority, years_required=ex.years_required,
                      language=ex.language, requirements=out, red_flags=ex.red_flags, summary=ex.summary)


def process(v: Vacancy, llm: LLM, embedder: Embedder, store: VectorStore,
            parsed: ParsedFacts, settings: Settings) -> Outcome:
    a = assess(v, llm, embedder, store, settings)
    d = decide(a, settings)
    if d.action in ("skip", "hard_skip"):
        return Outcome(vacancy_id=v.id, assessment=a, decision=d, status="skipped")

    confirmed = [c for c in parsed.chunks if c.status == "confirmed"]
    letter = llm.write(v, a.language, d.unmet, confirmed, parsed.rules)
    ok, issues = llm.check(letter, a.language, parsed.chunks)
    if len(letter) > settings.letter_max_chars:
        ok, issues = False, issues + [f"letter is {len(letter)} chars, limit {settings.letter_max_chars}"]
    needs_attention = d.action == "approve" or not ok
    return Outcome(vacancy_id=v.id, assessment=a, decision=d, letter=letter, check_ok=ok,
                   check_issues=issues, status="needs_attention" if needs_attention else "ready_for_review")
