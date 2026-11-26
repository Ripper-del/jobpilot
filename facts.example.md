# Candidate facts (example, fictional person)

This file is the ONLY source of truth for scoring and letters. Copy it to `facts.md`
(git-ignored) and replace it with your own facts. Sections decide how a line is used:

- `CONFIRMED` lines may be claimed and cited as evidence.
- `NOT DONE` lines must never be claimed; a vacancy that asks for them counts as unmet.
- `UNKNOWN` lines are not proven and count as unmet until you move them to CONFIRMED.
- `Writing rules` are passed to the letter writer verbatim and are not searched.

## CONFIRMED experience
- Alex Example has 1.5 years of commercial experience as a backend developer in two small teams.
- Built and maintained REST APIs with FastAPI and PostgreSQL for an internal reporting tool.
- Wrote Python scrapers with Playwright that collect product data into PostgreSQL.
- Containerized services with Docker and deployed them to a Linux VPS with GitHub Actions CI.
- Uses an AI coding assistant daily and reviews every diff before merging.
- Built a Telegram bot with an LLM that summarizes daily sales metrics for a team.

## CONFIRMED skills
- Python 3 with typing and asyncio, FastAPI, SQLAlchemy 2, Pydantic, pytest.
- PostgreSQL schema design, indexes, Alembic migrations, Redis for queues.
- Docker, Docker Compose, Linux, Git.
- LLM APIs, prompt design, structured output with JSON schemas.
- Prototype RAG over documents with local embeddings and PostgreSQL pgvector.

## NOT DONE
- RabbitMQ and Kafka in production.
- Airflow or other workflow orchestrators.
- Kubernetes beyond a basic local tutorial.
- Production-scale RAG, evaluation pipelines, drift monitoring.
- React or any frontend framework in a commercial project.
- Team lead or management experience; 2+ years of commercial Python experience.

## UNKNOWN
- Django REST Framework details, TypeScript, MySQL, GitLab CI, AWS beyond EC2.

## Writing rules
- Write in the language of the vacancy.
- Maximum 1000 characters including greeting and sign-off.
- Be honest about one key gap in one short sentence.
- Never invent numbers, employers, titles or tools. Use only the facts above.
- Pick 3-4 facts that match this vacancy; do not list everything.
- Sign off with the name "Alex Example".
