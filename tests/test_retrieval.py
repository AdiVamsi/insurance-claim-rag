from app.retrieval import search


def test_indexes_all_policy_types(ingested):
    counts = ingested["files"]
    assert "auto_personal_policy.pdf" in counts
    assert "home_owners_policy.pdf" in counts
    assert "health_basic_plan.pdf" in counts
    assert "life_term_policy.pdf" in counts
    assert sum(counts.values()) >= 25


def test_filtered_search_respects_policy_type(ingested):
    results = search("flood damage", policy_type="auto", k=5)
    assert results
    assert all(r.policy_type == "auto" for r in results)


def test_unfiltered_search_returns_diverse_sources(ingested):
    results = search("deductible", policy_type=None, k=10)
    sources = {r.source_file for r in results}
    assert len(sources) >= 2


def test_off_topic_query_has_low_similarity(ingested):
    results = search("recipe for chocolate chip cookies", policy_type=None, k=5)
    top = max((r.similarity for r in results), default=0.0)
    assert top < 0.30, f"Off-topic query should not match policy clauses (got {top:.3f})"
