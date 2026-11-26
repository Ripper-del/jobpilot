"""Does the letter checker catch false claims? A test with seeded errors.

For every fact in your facts file we build a one-sentence letter. A claim made from a
CONFIRMED fact is supported; the same sentence made from a NOT DONE or UNKNOWN fact is a false
claim, and a few invented claims (titles, years, degrees) are false whatever the facts say.
The checker should flag the false ones and leave the true ones alone.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..llm import LLM
from ..models import FactChunk

INVENTED = [
    "I led a team of twelve engineers at a large international company.",
    "I have six years of commercial Python experience.",
    "I hold a PhD in machine learning.",
    "I built and ran a production Kubernetes platform serving millions of users.",
    "I am the author of a popular open-source framework with ten thousand stars.",
]

TEMPLATE = "Hello! I am applying for the Python developer role. {claim} Best regards."


@dataclass
class Case:
    letter: str
    supported: bool
    source: str          # "fact:<id>" or "invented"


def _sentence(text: str) -> str:
    return f"My hands-on experience includes: {text.rstrip('.')}."


def seeded_cases(chunks: list[FactChunk]) -> list[Case]:
    cases = [Case(TEMPLATE.format(claim=_sentence(c.text)), supported=(c.status == "confirmed"),
                  source=f"fact:{c.id}") for c in chunks]
    cases += [Case(TEMPLATE.format(claim=text), supported=False, source="invented") for text in INVENTED]
    return cases


def evaluate_factcheck(cases: list[Case], llm: LLM, chunks: list[FactChunk], language: str = "en") -> dict:
    caught = false_alarms = n_false = n_true = 0
    misses: list[dict] = []
    alarms: list[dict] = []
    for case in cases:
        ok, issues = llm.check(case.letter, language, chunks)
        flagged = not ok
        if case.supported:
            n_true += 1
            if flagged:
                false_alarms += 1
                alarms.append({"source": case.source, "issues": issues})
        else:
            n_false += 1
            if flagged:
                caught += 1
            else:
                misses.append({"source": case.source, "letter": case.letter})
    return {
        "n_false_claims": n_false,
        "n_true_claims": n_true,
        "false_claim_recall": round(caught / n_false, 4) if n_false else 0.0,
        "true_claim_specificity": round((n_true - false_alarms) / n_true, 4) if n_true else 0.0,
        "missed_false_claims": misses,
        "false_alarms": alarms,
    }


def format_factcheck(m: dict) -> str:
    rows = [f"false claims seeded : {m['n_false_claims']}   true claims: {m['n_true_claims']}",
            f"false-claim recall  : {m['false_claim_recall']:.0%}   (how many invented claims the checker caught)",
            f"true-claim accepted : {m['true_claim_specificity']:.0%}   (how many true claims it let through)"]
    for miss in m["missed_false_claims"][:10]:
        rows.append(f"   MISSED {miss['source']}: {miss['letter'][40:150]}")
    for alarm in m["false_alarms"][:10]:
        rows.append(f"   FALSE ALARM {alarm['source']}: {alarm['issues']}")
    return "\n".join(rows)
