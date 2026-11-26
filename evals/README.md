# Evaluation

How do you know the scorer is any good? You label real vacancies yourself and measure it.

## What is measured

**Scorer** (`python -m jobpilot eval`): for every labelled vacancy the pipeline runs without
writing a letter, and its answer is compared with yours.

| Metric | Meaning |
|---|---|
| relevance / seniority / decision accuracy | agreement with your labels |
| **false auto rate** | the system wanted to apply where you would not (dangerous) |
| auto precision | of its "auto" calls, how many you agree with |
| unmet recall | of the requirements you said you lack, how many the system treated as unmet or unknown |
| **false met** | it claimed you meet something you told us you do not (the cardinal sin) |

**Letter checker** (`python -m jobpilot eval-factcheck`): one-sentence letters are built from
your facts. A claim from a CONFIRMED fact is true; the same sentence from a NOT DONE or UNKNOWN
fact, plus a few invented claims (a PhD, a team of twelve), is false. The checker should flag the
false ones and accept the true ones: false-claim recall and true-claim acceptance.

## Your own golden set (stays on your machine)

```bash
python -m jobpilot sample --n 80      # varied sample of real vacancies  -> data/eval/sample.jsonl
python -m jobpilot label              # label them in the terminal, resumable -> data/eval/golden.jsonl
python -m jobpilot eval --save-baseline            # needs ANTHROPIC_API_KEY; writes data/eval/baseline.json
python -m jobpilot eval --baseline data/eval/baseline.json --check   # after changing a prompt or a model
python -m jobpilot eval-factcheck
```

Label before you look at what the system says, and label what *you* would do:
`relevant` y/n, `seniority`, `decision` (skip / approve / apply) and `unmet` (words from the vacancy
naming requirements you lack). `data/` is git-ignored: your labels describe you, so they are not
published. Only aggregate numbers will be.

## The CI gate (public, deterministic)

`evals/example/golden.jsonl` is a small synthetic set labelled by hand against `facts.example.md`.
CI runs the pipeline on it with the offline test doubles (`FakeLLM`, `FakeEmbedder`) and fails if
any metric drops below `evals/example/baseline.json`, with zero tolerance for `false_met` and
`false_auto_rate`. What this gate protects: the deterministic logic (retrieval, the grounding guard,
the decision rules). It says nothing about how good a real model is; that is what the local run
with your own golden set measures.

## What the harness already found

While building the example set, `false_met` was 1: "MySQL databases" counted as met, because the
guard only compared a cited CONFIRMED fact with NOT DONE facts. An UNKNOWN fact that matched the
requirement better was ignored. The guard now treats a better-matching UNKNOWN fact as blocking
(`pipeline._grounded`), and `tests/test_pipeline.py` keeps it fixed.
