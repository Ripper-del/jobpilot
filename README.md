# jobpilot

[![CI](https://github.com/Ripper-del/jobpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Ripper-del/jobpilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Claude](https://img.shields.io/badge/LLM-Claude-D97757)
![License](https://img.shields.io/badge/license-MIT-green)

> **In one sentence:** a RAG pipeline that matches job requirements against verified facts about a
> candidate, where hallucinated matches are blocked by code and the blocking is measured by an
> evaluation harness in CI.

A job-search copilot that **cannot make things up about you**. It reads vacancies from public
RSS feeds, compares every requirement with a file of verified facts using retrieval (RAG on
PostgreSQL + pgvector), drafts a short letter from those facts only, has a second model check
the letter, and leaves the decision to a human. It never submits anything by itself.

```
RSS (DOU, Djinni) -> vacancies (PostgreSQL)
                          |
          extract requirements (LLM, structured JSON)
                          |
      for each requirement: embed -> top-k facts from pgvector   <- facts.md, chunked per bullet,
                          |                                         tagged CONFIRMED / NOT DONE / UNKNOWN
          judge: met / unmet / unknown + cited fact ids (LLM)
                          |
          grounding guard (code, not a prompt): "met" survives only if a cited
          CONFIRMED fact is close enough and no NOT DONE fact matches better
                          |
          decision rules (pure code): skip | hard skip | needs approval | ready
                          |
          letter (LLM) -> fact check (LLM) -> human review
```

## Why it is built this way

- **Prompts are not guarantees.** The model's verdict is only a proposal. The grounding guard in
  [`pipeline.py`](jobpilot/pipeline.py) is plain code with unit tests: a model that says "met"
  without evidence, or ignores a contradicting NOT DONE fact, is overridden (see
  `tests/test_pipeline.py`).
- **"Unknown" is a first-class answer.** Anything the facts do not prove counts as unmet, instead of
  a polite guess.
- **Human in the loop.** Outputs are `ready_for_review` or `needs_attention`. There is no auto-apply
  and no scraping behind logins; this repository uses public RSS feeds only.
- **Offline-testable.** `FakeLLM` and a hashing `FakeEmbedder` run the whole pipeline without keys
  or a model server. Real embeddings come from a local Ollama model.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ (typing, Pydantic models) |
| LLM | Anthropic Claude: a fast model scores, a stronger one writes, a fast one fact-checks |
| Retrieval | PostgreSQL 17 + pgvector, local embeddings via Ollama (`nomic-embed-text`) |
| API | FastAPI (OpenAPI docs at `/docs`) |
| Storage | SQLAlchemy 2, PostgreSQL |
| Tests and CI | pytest (unit + pgvector integration), ruff, GitHub Actions with an evaluation gate |
| Packaging | Docker Compose (db + api) |

## Quick start

```bash
cp .env.example .env                    # add ANTHROPIC_API_KEY
cp facts.example.md facts.md            # then write YOUR facts (facts.md is git-ignored)
docker compose up -d db                 # PostgreSQL 17 + pgvector
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"

python -m jobpilot index-facts          # chunk, embed, store facts
python -m jobpilot ingest               # pull new vacancies from feeds.yaml
python -m jobpilot process --limit 10   # score and draft
python -m jobpilot serve                # HTTP API on :8000 (see /docs)
```

Embeddings: `EMBED_PROVIDER=ollama` (default, `nomic-embed-text`, 768 dims) or `fake`.
Changing the embedding model means changing `EMBED_DIM` and re-indexing.

**Try it without keys or a model server** (offline test doubles, the same run CI does):

```bash
pip install -e ".[dev]"
python -m jobpilot eval --golden evals/example/golden.jsonl --facts facts.example.md \
  --llm fake --embedder fake --baseline evals/example/baseline.json --check --no-save
```

```
items evaluated: 10
relevance accuracy : 100%
decision accuracy  : 100%
false auto rate    : 0%   (it wanted to apply where you would not)
unmet recall       : 100%   (13 requirements you lack)
false met          : 0   (claimed you meet something you told us you do not)
no regression against the baseline
```

These numbers come from a small synthetic set with fake models: they show the deterministic logic
works, not how good a real model is (see [Evaluation](#evaluation)).

## HTTP API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | liveness check |
| POST | `/facts/index` | chunk, embed and store the facts file |
| POST | `/ingest` | pull new vacancies from the feeds |
| GET | `/vacancies` | list stored vacancies |
| POST | `/vacancies/{id}/process` | score one vacancy and, if it fits, draft and check a letter |
| GET | `/outcomes` | processed results, filter with `?status=ready_for_review` |

## Collecting the market

```bash
python -m jobpilot collect              # DOU (40 categories x 4 experience levels) and every Djinni keyword
python -m jobpilot export               # data/vacancies.jsonl (git-ignored)
python -m jobpilot report               # market statistics + gap analysis against your facts
```

Findings from probing the sources, so nobody has to rediscover them: the DOU feed returns at most
25 items per request and ignores `page`; Djinni returns up to about 100 per keyword. So "everything"
is a matrix of queries, run regularly, accumulating in PostgreSQL (the `queries` column records which
feeds returned each vacancy). work.ua is not supported: it has no RSS and shows a human check to
automated browsers, and this project does not try to get around that.

The report counts term mentions in a focus set (python / AI / data / automation / QA roles,
junior to middle) and marks each term as confirmed, partly, NOT DONE, unknown or not mentioned in
*your* facts. Mentions are not strict requirements.

## Evaluation

Hand-label real vacancies, measure the scorer and the letter checker, gate changes in CI.
See [`evals/README.md`](evals/README.md).

```bash
python -m jobpilot sample --n 80 && python -m jobpilot label     # your labels stay local
python -m jobpilot eval --save-baseline && python -m jobpilot eval-factcheck
```

## Tests

```bash
pytest -m "not integration"   # fast, no services
pytest                        # also runs the pgvector integration tests (needs the db container)
```

The integration tests use their own `jobpilot_test` database, so your data is never touched.

## Feed health and the open-vacancy check

- **Feed health** (`python -m jobpilot health`, also printed after `collect`): every collection run
  records how many items each query returned. A scraper that breaks usually does not crash, it just
  returns nothing, so the check looks for four things: a source with no new vacancy for 36 hours, a failed
  request, a query that normally returns items and now returns almost none, and a run that saw far
  fewer vacancies than usual. The command exits with code 1 when there is an alert, so it can sit in
  cron. Drop and coverage alerts need at least three earlier runs.
- **Open-vacancy check** (on by default in `process`, `--no-live-check` to skip): before any model call
  the vacancy page is requested once. HTTP 404/410, or a page without the apply control, means
  closed: the vacancy is skipped and costs no tokens. Timeouts, 403 and 5xx mean unknown and are never
  treated as closed. Checked on 16 live pages of DOU and Djinni (all open, none wrongly closed). I could
  not observe a real closed page of either site, so the "closed" rule rests on the 404 case and the
  missing apply control; see the note in [`liveness.py`](jobpilot/liveness.py).

## Related work

Looked at on 2026-11-21 from public pages; for most projects only the README or an article was read,
not the code. Several Ukrainian job-search tools exist; none of the ones below documents a measured
check that letters stay true to the facts.

| Project | What it does | Applies by itself? | How it relates |
|---|---|---|---|
| [JobRadar](https://github.com/yliashenko/jobradar) | local collection (DOU, Djinni), LLM scoring against a CV, Telegram alerts, letter generator | no | closest in spirit; no evaluation harness described |
| TheOfferly (closed product) | monitors DOU, Djinni, robota.ua, LinkedIn; prepares CV, letter, interview prep | no, "the user presses Send" | same human-in-the-loop idea |
| [job-search-skill](https://github.com/ua-job-search/job-search-skill) (Claude Code skill) | scans Djinni, Work.ua, Robota.ua, scores 0-100, writes letters | yes, by its author's description (browser login, form, send) | the opposite choice, see below |
| [ai-job-search](https://github.com/ai-job-search-dev/ai-job-search) | Claude Code framework: profile, ranking, drafter plus reviewer agent, ATS check | no, "before you hit send" | most thorough fact policy of the skills; its own note says the defences are instruction-level, not a sandbox |
| [resume-tailoring-skill](https://github.com/varunr89/resume-tailoring-skill) | resume tailoring from a resume library | no | "never fabricate" is a stated principle; no mechanism described |
| [EasyApplyJobsBot](https://github.com/wodsuz/EasyApplyJobsBot) | LinkedIn Easy Apply automation | yes | LinkedIn only (Djinni is listed as future work); password in a plain config file |

**Choices made here, and why**

- **No auto-apply.** DOU's rules say: "Не використовуйте інструменти для автоматичних відгуків на
  вакансії" (do not use tools for automatic applications), and mass applications are banned too, with
  profile blocking as the penalty. The other sites' terms could not be read. A draft that a human sends
  is also the better letter.
- **Public RSS only, no logins, no passwords.**
- **The check on facts is code, and it is measured.** The grounding guard is a function with unit
  tests; the golden set, the seeded false claims and the CI gate in [`evals/`](evals/README.md) say how
  well it works. Instruction-level promises ("never fabricate") are what the projects above rely on.

**What jobpilot does not do** that others do: apply on your behalf, tailor a resume, interview
preparation, LinkedIn.

## Status and roadmap

Working now: ingestion (DOU, Djinni RSS), facts chunking, pgvector retrieval, requirement
extraction, grounded verdicts, decision rules, letter drafting and checking, HTTP API, CLI, CI.

Also done: market collection and gap report, feed health checks, open-vacancy check, evaluation
harness (sampling, terminal labelling, metrics, baseline comparison, seeded fact-check test, CI gate).

Next:

1. Label a real golden set of about 80 vacancies and publish the measured numbers here.
2. LangGraph agent graph with a human approval node; Celery + Redis worker.
3. Small dashboard with funnel and quality metrics.
4. Deployment on a VPS and a short demo recording.

Results will be published only after they are measured; this README will not claim numbers it
cannot back with the evaluation harness.

## Configuration

See [`.env.example`](.env.example) and [`jobpilot/config.py`](jobpilot/config.py): models, the
approval threshold (`approval_unmet_threshold`), hard-skip rules, and `min_evidence_score`
(how close a cited fact must be, tune it per embedding model).

## License

MIT
