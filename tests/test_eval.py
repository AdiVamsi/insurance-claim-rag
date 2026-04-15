"""Gold-set evaluation harness.

Computes three metrics over data/eval/gold_qa.jsonl and prints a Markdown table
suitable for pasting into the README:

  - retrieval_hit_at_3:  did the expected (source, section) appear in the top-3
                         retrieved chunks for in-scope queries?
  - refusal_precision:   for out-of-scope queries, did top retrieval similarity
                         fall below the configured threshold (i.e. the
                         retrieval-gate would refuse)?
  - citation_consistency: when a clause was retrieved at top-1, was its
                          policy_type the one we expected?

The harness intentionally does NOT call the LLM. Retrieval + threshold checks
are the regression surface most likely to silently drift; LLM answer quality
is checked by hand. This keeps `pytest` runnable on a fresh clone without
network or API keys.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import get_settings
from app.retrieval import search

ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = ROOT / "data" / "eval" / "gold_qa.jsonl"


def _load_gold() -> list[dict]:
    return [json.loads(line) for line in GOLD_PATH.read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def gold():
    return _load_gold()


def _hit(results, expected_source: str, expected_section: str) -> bool:
    for r in results:
        if r.source_file == expected_source and r.section_heading == expected_section:
            return True
    return False


def test_gold_eval_and_print_table(ingested, gold, capsys):
    s = get_settings()
    in_scope = [g for g in gold if not g["should_refuse"]]
    out_scope = [g for g in gold if g["should_refuse"]]

    hits_at_3 = 0
    hits_at_1 = 0
    citation_consistency_hits = 0
    citation_consistency_total = 0
    per_row: list[tuple[str, str, bool]] = []

    for g in in_scope:
        results = search(g["query"], policy_type=None, k=5)
        top3 = results[:3]
        hit3 = _hit(top3, g["expected_source"], g["expected_section"])
        if hit3:
            hits_at_3 += 1
        if _hit(results[:1], g["expected_source"], g["expected_section"]):
            hits_at_1 += 1
        if results:
            citation_consistency_total += 1
            if results[0].policy_type == g["expected_policy_type"]:
                citation_consistency_hits += 1
        per_row.append((g["id"], "answer", hit3))

    correct_refusals = 0
    for g in out_scope:
        results = search(g["query"], policy_type=None, k=5)
        top_sim = max((r.similarity for r in results), default=0.0)
        would_refuse = top_sim < s.min_retrieval_similarity
        if would_refuse:
            correct_refusals += 1
        per_row.append((g["id"], "refuse", would_refuse))

    hit_at_3 = hits_at_3 / len(in_scope)
    hit_at_1 = hits_at_1 / len(in_scope)
    refusal_precision = correct_refusals / max(1, len(out_scope))
    citation_consistency = citation_consistency_hits / max(1, citation_consistency_total)

    table = [
        "",
        "| Metric | Value | N |",
        "|---|---|---|",
        f"| Retrieval hit@1 | {hit_at_1:.0%} | {len(in_scope)} |",
        f"| Retrieval hit@3 | {hit_at_3:.0%} | {len(in_scope)} |",
        f"| Refusal precision (out-of-scope) | {refusal_precision:.0%} | {len(out_scope)} |",
        f"| Citation policy-type consistency | {citation_consistency:.0%} | {citation_consistency_total} |",
        "",
        "Per-question:",
        "",
        "| ID | Mode | Pass |",
        "|---|---|---|",
    ]
    for qid, mode, ok in per_row:
        table.append(f"| {qid} | {mode} | {'OK' if ok else 'MISS'} |")

    print("\n".join(table))
    # Also write to a file the README can reference for reproducibility.
    (ROOT / "data" / "eval" / "last_run.md").write_text("\n".join(table))

    # Hard floors: if these regress, we want a red bar, not just a printout.
    assert hit_at_3 >= 0.85, f"Retrieval hit@3 regressed to {hit_at_3:.0%}"
    assert refusal_precision >= 0.5, f"Refusal precision regressed to {refusal_precision:.0%}"

    # Force capsys output to surface in pytest -q output.
    captured = capsys.readouterr()
    print(captured.out)
