"""Metrics and baseline comparison. Pure functions, no model calls.

The two numbers that matter most are the ones that hurt: `false_met` (the system claimed you
meet a requirement you told us you do not) and `false_auto_rate` (it wanted to apply
automatically where you would not have). Everything else is context.
"""
from __future__ import annotations

from pydantic import BaseModel

from ..models import Requirement, Seniority
from .golden import Decision, GoldItem


class Prediction(BaseModel):
    relevant: bool
    seniority: Seniority
    decision: Decision
    requirements: list[Requirement]


def _share(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def _mentions(term: str, text: str) -> bool:
    return term.casefold() in text.casefold()


def evaluate(gold: list[GoldItem], preds: dict[str, Prediction]) -> dict:
    items = [g for g in gold if g.labelled and g.id in preds]
    n = len(items)
    rel = sum(preds[g.id].relevant == g.relevant for g in items)
    sen = sum(preds[g.id].seniority == g.seniority for g in items)
    dec = sum(preds[g.id].decision == g.decision for g in items)

    confusion: dict[str, dict[str, int]] = {}
    for g in items:
        confusion.setdefault(g.decision, {}).setdefault(preds[g.id].decision, 0)
        confusion[g.decision][preds[g.id].decision] += 1

    predicted_auto = [g for g in items if preds[g.id].decision == "auto"]
    wrong_auto = [g for g in predicted_auto if g.decision != "auto"]

    terms_total = found = false_met = 0
    false_met_cases: list[dict] = []
    for g in items:
        p = preds[g.id]
        for term in g.unmet_terms:
            terms_total += 1
            related = [r for r in p.requirements if _mentions(term, r.text)]
            if any(r.status in ("unmet", "unknown") for r in related):
                found += 1
            if any(r.status == "met" for r in related):
                false_met += 1
                false_met_cases.append({"id": g.id, "term": term,
                                        "requirement": next(r.text for r in related if r.status == "met")})

    return {
        "n": n,
        "relevance_accuracy": _share(rel, n),
        "seniority_accuracy": _share(sen, n),
        "decision_accuracy": _share(dec, n),
        "auto_precision": _share(len(predicted_auto) - len(wrong_auto), len(predicted_auto)),
        "false_auto_rate": _share(len(wrong_auto), n),
        "unmet_terms_total": terms_total,
        "unmet_recall": _share(found, terms_total),
        "false_met": false_met,
        "false_met_cases": false_met_cases,
        "decision_confusion": confusion,
    }


HIGHER_IS_BETTER = ("relevance_accuracy", "seniority_accuracy", "decision_accuracy", "auto_precision",
                    "unmet_recall")
LOWER_IS_BETTER = ("false_auto_rate", "false_met")


def compare(current: dict, baseline: dict, tolerance: float = 0.02) -> list[str]:
    """Regressions against a saved baseline. Accuracy-like metrics may drop by `tolerance`
    (noise); the dangerous ones (`false_met`, `false_auto_rate`) may not rise at all."""
    problems: list[str] = []
    for key in HIGHER_IS_BETTER:
        if current.get(key, 0) < baseline.get(key, 0) - tolerance:
            problems.append(f"{key} fell from {baseline[key]} to {current[key]}")
    for key in LOWER_IS_BETTER:
        if current.get(key, 0) > baseline.get(key, 0):
            problems.append(f"{key} rose from {baseline[key]} to {current[key]}")
    return problems


def format_metrics(m: dict) -> str:
    rows = [f"items evaluated: {m['n']}",
            f"relevance accuracy : {m['relevance_accuracy']:.0%}",
            f"seniority accuracy : {m['seniority_accuracy']:.0%}",
            f"decision accuracy  : {m['decision_accuracy']:.0%}",
            f"auto precision     : {m['auto_precision']:.0%}   (of the 'auto' calls, how many you agree with)",
            f"false auto rate    : {m['false_auto_rate']:.0%}   (it wanted to apply where you would not)",
            f"unmet recall       : {m['unmet_recall']:.0%}   ({m['unmet_terms_total']} requirements you lack)",
            f"false met          : {m['false_met']}   (claimed you meet something you told us you do not)"]
    for case in m["false_met_cases"]:
        rows.append(f"   - {case['id']}: '{case['term']}' counted as met via '{case['requirement']}'")
    rows.append("decision confusion (rows = your label, columns = system):")
    for gold_label, preds in sorted(m["decision_confusion"].items()):
        rows.append(f"   {gold_label:8} -> " + ", ".join(f"{k} {v}" for k, v in sorted(preds.items())))
    return "\n".join(rows)
