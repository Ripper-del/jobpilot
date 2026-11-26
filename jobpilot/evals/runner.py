"""Run the scoring part of the pipeline over a golden set and measure it."""
from __future__ import annotations

from ..config import Settings
from ..decide import decide
from ..llm import LLM
from ..pipeline import assess
from ..rag.embeddings import Embedder
from ..rag.store import VectorStore
from .golden import GoldItem
from .metrics import Prediction, evaluate


def predict(items: list[GoldItem], llm: LLM, embedder: Embedder, store: VectorStore,
            settings: Settings) -> dict[str, Prediction]:
    out: dict[str, Prediction] = {}
    for item in items:
        a = assess(item.vacancy(), llm, embedder, store, settings)
        d = decide(a, settings)
        action = "skip" if d.action in ("skip", "hard_skip") else d.action
        out[item.id] = Prediction(relevant=a.relevant, seniority=a.seniority, decision=action,
                                  requirements=a.requirements)
    return out


def run_eval(items: list[GoldItem], llm: LLM, embedder: Embedder, store: VectorStore,
             settings: Settings) -> dict:
    labelled = [i for i in items if i.labelled]
    preds = predict(labelled, llm, embedder, store, settings)
    metrics = evaluate(labelled, preds)
    metrics["config"] = {
        "scorer_model": settings.scorer_model,
        "min_evidence_score": settings.min_evidence_score,
        "approval_unmet_threshold": settings.approval_unmet_threshold,
        "count_unknown_as_unmet": settings.count_unknown_as_unmet,
        "embed_provider": settings.embed_provider,
    }
    return metrics
