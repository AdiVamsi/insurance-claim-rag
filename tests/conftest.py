"""Test fixtures.

The retrieval and eval tests need a populated Chroma collection but must run
without network/LLM. We point Chroma at a session-scoped temp directory, ingest
once, and reuse it across tests.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session", autouse=True)
def _isolated_chroma(tmp_path_factory):
    chroma_dir = tmp_path_factory.mktemp("chroma")
    os.environ["CHROMA_DIR"] = str(chroma_dir)
    os.environ["CHROMA_COLLECTION"] = "test_policies"
    # Force a fresh settings load so the env vars take effect.
    from app.config import get_settings
    get_settings.cache_clear()
    yield


@pytest.fixture(scope="session")
def ingested(_isolated_chroma):
    policies = ROOT / "data" / "policies"
    if not any(policies.glob("*.pdf")):
        pytest.skip("Synthetic policy PDFs not generated. Run python scripts/generate_policies.py")
    from app.ingest import ingest_directory
    result = ingest_directory(policies, reset=True)
    assert result["total_chunks"] > 0
    return result
