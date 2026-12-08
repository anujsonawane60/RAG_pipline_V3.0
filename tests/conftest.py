"""Test configuration.

Environment variables are set before any app module is imported, because
``Config`` reads them at class-definition time.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("COHERE_API_KEY", "test-cohere-key")
os.environ.setdefault("PINECONE_API_KEY", "test-pinecone-key")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-that-is-long-enough-to-pass-validation")
os.environ.setdefault("HOST_PASSWORD", "test-admin-password")
os.environ.setdefault("HOST_USERNAME", "host_admin")
# Keep tests offline and deterministic: no LLM-dependent pipeline stages.
os.environ.setdefault("CONTEXTUAL_RETRIEVAL", "false")
os.environ.setdefault("MULTI_QUERY", "false")
os.environ.setdefault("QUERY_CONDENSATION", "false")
os.environ.setdefault("CORRECTIVE_RAG", "false")
os.environ.setdefault("SEMANTIC_CACHE", "false")
os.environ.setdefault("TRACE_LOG_ENABLED", "false")

import pytest  # noqa: E402


@pytest.fixture
def tmp_data_dir(tmp_path, monkeypatch):
    """Point the app's data directory at a temp dir for the duration of a test."""
    from app.config import Config

    monkeypatch.setattr(Config, "DATA_DIR", str(tmp_path))
    return tmp_path
