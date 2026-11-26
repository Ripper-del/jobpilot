from jobpilot.rag.chunking import parse_facts


def test_chunks_carry_status_from_their_section(parsed):
    by_status = {}
    for c in parsed.chunks:
        by_status.setdefault(c.status, []).append(c)
    assert {"confirmed", "not_done", "unknown"} <= set(by_status)
    assert any("RabbitMQ" in c.text for c in by_status["not_done"])
    assert any("FastAPI" in c.text for c in by_status["confirmed"])


def test_writing_rules_are_kept_out_of_the_index(parsed):
    assert "Never invent numbers" in parsed.rules
    assert all("Never invent numbers" not in c.text for c in parsed.chunks)


def test_ids_are_unique_and_sequential(parsed):
    ids = [c.id for c in parsed.chunks]
    assert ids == list(range(1, len(ids) + 1))


def test_parse_ignores_text_outside_known_sections():
    md = "# Title\nintro\n- stray bullet\n## CONFIRMED a\n- one\n## Other\n- two\n## NOT DONE\n- three"
    chunks = parse_facts(md).chunks
    assert [(c.status, c.text) for c in chunks] == [("confirmed", "one"), ("not_done", "three")]


def test_a_bullet_continues_on_indented_lines():
    md = ("## CONFIRMED skills\n"
          "- Docker, Linux, AWS (EC2 for apps,\n"
          "  S3 for backups), Git, pytest.\n"
          "- Second bullet\n"
          "\n"
          "Stray paragraph that is not part of any bullet.\n"
          "## NOT DONE\n"
          "- Kubernetes beyond basic\n"
          "  hands-on level.\n")
    chunks = parse_facts(md).chunks
    assert [c.text for c in chunks] == [
        "Docker, Linux, AWS (EC2 for apps, S3 for backups), Git, pytest.",
        "Second bullet",
        "Kubernetes beyond basic hands-on level.",
    ]
    assert chunks[2].status == "not_done"


def test_retrieval_finds_the_matching_fact(store, embedder):
    hit = store.search(embedder.embed(["RabbitMQ message broker"])[0], 1)[0]
    assert hit.chunk.status == "not_done" and "RabbitMQ" in hit.chunk.text

    hit = store.search(embedder.embed(["FastAPI and PostgreSQL REST APIs"])[0], 1)[0]
    assert hit.chunk.status == "confirmed"


def test_search_returns_k_results_sorted_by_score(store, embedder):
    hits = store.search(embedder.embed(["Docker Linux deployment"])[0], 3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
