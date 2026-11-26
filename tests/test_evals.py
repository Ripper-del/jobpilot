import json
from pathlib import Path

import pytest

from jobpilot.config import ROOT, Settings
from jobpilot.evals.factcheck import INVENTED, evaluate_factcheck, seeded_cases
from jobpilot.evals.golden import GoldItem, load_items, save_items
from jobpilot.evals.labeling import label_loop
from jobpilot.evals.metrics import Prediction, compare, evaluate
from jobpilot.evals.runner import run_eval
from jobpilot.evals.sampling import build_sample
from jobpilot.llm import FakeLLM
from jobpilot.models import Requirement, Vacancy

EXAMPLE = ROOT / "evals" / "example"


def gold(id="g:1", decision="auto", unmet=(), relevant=True, seniority="junior") -> GoldItem:
    return GoldItem(id=id, title="t", description="d", relevant=relevant, seniority=seniority,
                    decision=decision, unmet_terms=list(unmet))


def pred(decision="auto", reqs=(), relevant=True, seniority="junior") -> Prediction:
    return Prediction(relevant=relevant, seniority=seniority, decision=decision,
                      requirements=[Requirement(text=t, mandatory=True, status=s) for t, s in reqs])


def test_metrics_count_the_dangerous_errors():
    items = [gold("a", "auto"), gold("b", "skip"), gold("c", "approve", unmet=["Kafka", "RabbitMQ"])]
    preds = {
        "a": pred("auto"),
        "b": pred("auto"),                                   # wanted to apply where the human would skip
        "c": pred("approve", reqs=[("Kafka streaming", "unmet"), ("RabbitMQ broker", "met")]),
    }
    m = evaluate(items, preds)
    assert m["n"] == 3 and m["decision_accuracy"] == round(2 / 3, 4)
    assert m["false_auto_rate"] == round(1 / 3, 4) and m["auto_precision"] == 0.5
    assert m["unmet_terms_total"] == 2 and m["unmet_recall"] == 0.5
    assert m["false_met"] == 1 and m["false_met_cases"][0]["term"] == "RabbitMQ"
    assert m["decision_confusion"]["skip"] == {"auto": 1}


def test_unlabelled_items_are_ignored():
    unlabelled = GoldItem(id="u", title="t", description="d")
    assert not unlabelled.labelled
    assert evaluate([unlabelled, gold("a")], {"a": pred(), "u": pred()})["n"] == 1


def test_compare_allows_noise_but_not_false_met():
    base = {"decision_accuracy": 0.9, "relevance_accuracy": 1, "seniority_accuracy": 1, "auto_precision": 1,
            "unmet_recall": 1, "false_auto_rate": 0, "false_met": 0}
    assert compare({**base, "decision_accuracy": 0.89}, base) == []                 # within tolerance
    assert any("decision_accuracy" in p for p in compare({**base, "decision_accuracy": 0.8}, base))
    assert any("false_met" in p for p in compare({**base, "false_met": 1}, base))   # zero tolerance
    assert any("false_auto_rate" in p for p in compare({**base, "false_auto_rate": 0.1}, base))


def test_example_golden_set_has_no_regression(parsed, embedder, store):
    """The CI gate: the pipeline's deterministic logic must keep matching the human labels."""
    items = load_items(EXAMPLE / "golden.jsonl")
    assert len(items) >= 10 and all(i.labelled for i in items)
    m = run_eval(items, FakeLLM(), embedder, store, Settings(embed_provider="fake", embed_dim=1024))
    baseline = json.loads((EXAMPLE / "baseline.json").read_text(encoding="utf-8"))
    assert compare(m, baseline) == []
    assert m["false_met"] == 0


def test_golden_set_round_trips(tmp_path):
    path = tmp_path / "g.jsonl"
    save_items(path, [gold("a"), gold("b", unmet=["x"])])
    assert [i.id for i in load_items(path)] == ["a", "b"]
    assert load_items(tmp_path / "missing.jsonl") == []


def _vac(i, title, desc="x" * 250, company="", source="dou"):
    return Vacancy(id=f"{source}:{i}", source=source, url="u", title=title, company=company, description=desc)


def test_sampling_is_varied_deterministic_and_filtered():
    vacancies = ([_vac(i, "Junior Python Developer", source="dou", company=f"C{i}") for i in range(30)]
                 + [_vac(100 + i, "Middle Python Developer", source="djinni") for i in range(30)]
                 + [_vac(200, "Senior Python Developer"), _vac(201, "Sales manager"), _vac(202, "Junior Python", desc="short")])
    a = build_sample(vacancies, n=20, seed=1)
    b = build_sample(vacancies, n=20, seed=1)
    assert [i.id for i in a] == [i.id for i in b]
    assert len(a) == 20
    assert {i.source for i in a} == {"dou", "djinni"}                   # both sources represented
    assert all(i.id not in ("dou:200", "dou:201", "dou:202") for i in a)


def test_labeling_is_resumable_and_validates_input(tmp_path):
    sample = tmp_path / "sample.jsonl"
    out = tmp_path / "golden.jsonl"
    save_items(sample, [GoldItem(id=f"x:{i}", title=f"Job {i}", description="text") for i in range(3)])

    answers = iter(["y", "j", "p", "", "zzz", "n", "u", "s", "kubernetes, 3+ years", "q"])   # 2nd item: bad key first
    done, total = label_loop(sample, out, read=lambda _: next(answers), show=lambda _: None)
    assert (done, total) == (2, 3)

    labelled = {i.id: i for i in load_items(out)}
    assert labelled["x:0"].decision == "auto" and labelled["x:0"].unmet_terms == []
    assert labelled["x:1"].relevant is False and labelled["x:1"].unmet_terms == ["kubernetes", "3+ years"]

    answers2 = iter(["y", "m", "a", "react"])
    done, total = label_loop(sample, out, read=lambda _: next(answers2), show=lambda _: None)
    assert (done, total) == (3, 3)


def test_factcheck_seeds_true_and_false_claims(parsed):
    cases = seeded_cases(parsed.chunks)
    assert len(cases) == len(parsed.chunks) + len(INVENTED)
    by_status = {c.status: c for c in parsed.chunks}
    supported = {c.source: c.supported for c in cases}
    assert supported[f"fact:{by_status['confirmed'].id}"] is True
    assert supported[f"fact:{by_status['not_done'].id}"] is False
    assert supported[f"fact:{by_status['unknown'].id}"] is False
    assert sum(1 for c in cases if c.source == "invented") == len(INVENTED)


def test_factcheck_metrics_with_a_naive_and_a_strict_checker(parsed):
    class Strict(FakeLLM):
        def check(self, letter, language, facts):
            return False, ["flagged"]

    cases = seeded_cases(parsed.chunks)
    naive = evaluate_factcheck(cases, FakeLLM(), parsed.chunks)            # accepts everything
    assert naive["false_claim_recall"] == 0.0 and naive["true_claim_specificity"] == 1.0
    strict = evaluate_factcheck(cases, Strict(), parsed.chunks)            # rejects everything
    assert strict["false_claim_recall"] == 1.0 and strict["true_claim_specificity"] == 0.0


@pytest.mark.parametrize("path", [EXAMPLE / "golden.jsonl"])
def test_example_set_is_synthetic_not_personal(path: Path):
    text = path.read_text(encoding="utf-8")
    assert "example.com" in text and "@" not in text
