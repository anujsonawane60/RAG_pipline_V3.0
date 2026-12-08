"""Centralized configuration.

Every retrieval knob is an environment variable so the evaluation harness can
sweep configurations without code changes -- that is what makes the before/after
numbers in `eval/` reproducible.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}")


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    # --- Credentials ---------------------------------------------------
    COHERE_API_KEY = os.getenv("COHERE_API_KEY")
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    TOGETHERAI_API_KEY = os.getenv("TOGETHERAI_API_KEY")

    # --- Vector store --------------------------------------------------
    # One shared index, one namespace per chatbot. The old design created an
    # index per chatbot, which exhausts the Pinecone index quota, costs money
    # per idle index, and takes seconds to provision.
    PINECONE_INDEX = os.getenv("PINECONE_INDEX", "rag-chatbot")
    PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
    PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
    DIMENSION = _env_int("EMBEDDING_DIMENSION", 1024)

    # --- Embeddings ----------------------------------------------------
    EMBED_MODEL = os.getenv("EMBED_MODEL", "embed-english-v3.0")
    # Cohere's embed endpoint accepts at most 96 texts per call. The old code
    # sent every chunk in one request, so any real document failed to ingest.
    EMBED_BATCH_SIZE = _env_int("EMBED_BATCH_SIZE", 96)

    # --- Chunking ------------------------------------------------------
    # Tokens, not characters. The old 500-character chunks were ~125 tokens
    # with zero overlap, so answers spanning a boundary were unretrievable.
    CHILD_CHUNK_TOKENS = _env_int("CHILD_CHUNK_TOKENS", 320)
    CHILD_CHUNK_OVERLAP_TOKENS = _env_int("CHILD_CHUNK_OVERLAP_TOKENS", 48)
    PARENT_CHUNK_TOKENS = _env_int("PARENT_CHUNK_TOKENS", 1400)

    # Prepend an LLM-written one-line description of each chunk's place in its
    # document before embedding ("contextual retrieval"). Costs one cheap LLM
    # call per batch of chunks at ingest time; measurably improves recall.
    CONTEXTUAL_RETRIEVAL = _env_bool("CONTEXTUAL_RETRIEVAL", True)
    CONTEXTUAL_BATCH_SIZE = _env_int("CONTEXTUAL_BATCH_SIZE", 10)

    # --- Retrieval -----------------------------------------------------
    DENSE_TOP_K = _env_int("DENSE_TOP_K", 40)
    SPARSE_TOP_K = _env_int("SPARSE_TOP_K", 40)
    RRF_K = _env_int("RRF_K", 60)           # Reciprocal Rank Fusion constant
    RERANK_CANDIDATES = _env_int("RERANK_CANDIDATES", 40)
    RERANK_TOP_N = _env_int("RERANK_TOP_N", 6)
    RERANK_MODEL = os.getenv("RERANK_MODEL", "rerank-v3.5")

    HYBRID_SEARCH = _env_bool("HYBRID_SEARCH", True)
    USE_RERANK = _env_bool("USE_RERANK", True)
    PARENT_EXPANSION = _env_bool("PARENT_EXPANSION", True)

    # Below this rerank relevance score a chunk is treated as noise. The old
    # pipeline always returned top_k=3 regardless of relevance, which handed
    # the model irrelevant text and invited hallucination.
    RELEVANCE_THRESHOLD = _env_float("RELEVANCE_THRESHOLD", 0.12)
    # If the single best chunk is below this, refuse rather than guess.
    ABSTAIN_THRESHOLD = _env_float("ABSTAIN_THRESHOLD", 0.05)

    # --- Query understanding -------------------------------------------
    # Rewrite follow-ups into standalone questions before embedding. Without
    # this, "what about the second one?" embeds as semantic noise.
    QUERY_CONDENSATION = _env_bool("QUERY_CONDENSATION", True)
    MULTI_QUERY = _env_bool("MULTI_QUERY", True)
    MULTI_QUERY_COUNT = _env_int("MULTI_QUERY_COUNT", 3)
    # Embed a hypothetical answer instead of only the question (HyDE).
    USE_HYDE = _env_bool("USE_HYDE", False)
    # Grade retrieved context and retry with a rewritten query if it is weak
    # (corrective RAG).
    CORRECTIVE_RAG = _env_bool("CORRECTIVE_RAG", True)
    CORRECTIVE_MAX_RETRIES = _env_int("CORRECTIVE_MAX_RETRIES", 1)

    # --- Generation ----------------------------------------------------
    DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER", "cohere")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    COHERE_MODEL = os.getenv("COHERE_MODEL", "command-r-plus-08-2024")
    TOGETHERAI_MODEL = os.getenv(
        "TOGETHERAI_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo"
    )
    # Utility calls (query rewriting, grading, chunk context) use a cheap model.
    UTILITY_PROVIDER = os.getenv("UTILITY_PROVIDER", "cohere")
    UTILITY_MODEL = os.getenv("UTILITY_MODEL", "command-r-08-2024")

    GENERATION_TEMPERATURE = _env_float("GENERATION_TEMPERATURE", 0.2)
    GENERATION_MAX_TOKENS = _env_int("GENERATION_MAX_TOKENS", 900)
    LLM_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT_SECONDS", 60.0)

    # --- Caching -------------------------------------------------------
    SEMANTIC_CACHE = _env_bool("SEMANTIC_CACHE", True)
    SEMANTIC_CACHE_THRESHOLD = _env_float("SEMANTIC_CACHE_THRESHOLD", 0.97)
    SEMANTIC_CACHE_TTL_SECONDS = _env_int("SEMANTIC_CACHE_TTL_SECONDS", 3600)
    SEMANTIC_CACHE_MAX_ENTRIES = _env_int("SEMANTIC_CACHE_MAX_ENTRIES", 500)

    # --- Chat history --------------------------------------------------
    HISTORY_TURNS_IN_PROMPT = _env_int("HISTORY_TURNS_IN_PROMPT", 4)

    # --- Auth ----------------------------------------------------------
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
    ALGORITHM = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES = _env_int("ACCESS_TOKEN_EXPIRE_MINUTES", 60)
    HOST_USERNAME = os.getenv("HOST_USERNAME", "host_admin")
    HOST_PASSWORD = os.getenv("HOST_PASSWORD")
    MIN_PASSWORD_LENGTH = _env_int("MIN_PASSWORD_LENGTH", 10)

    # --- Limits --------------------------------------------------------
    MAX_UPLOAD_SIZE_MB = _env_int("MAX_UPLOAD_SIZE_MB", 10)
    MAX_QUERY_LENGTH = _env_int("MAX_QUERY_LENGTH", 2000)
    RATE_LIMIT_ASK_PER_MINUTE = _env_int("RATE_LIMIT_ASK_PER_MINUTE", 20)
    RATE_LIMIT_UPLOAD_PER_MINUTE = _env_int("RATE_LIMIT_UPLOAD_PER_MINUTE", 5)

    # --- Storage / observability ---------------------------------------
    DATA_DIR = os.getenv("DATA_DIR", "data")
    TRACE_LOG_ENABLED = _env_bool("TRACE_LOG_ENABLED", True)
    TRACE_LOG_PATH = os.getenv("TRACE_LOG_PATH", "")  # "" = stdout only

    MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @classmethod
    def validate_env_vars(cls):
        """Fail fast at startup rather than at first request."""
        missing = []
        if not cls.COHERE_API_KEY:
            missing.append("COHERE_API_KEY (embeddings and reranking)")
        if not cls.PINECONE_API_KEY:
            missing.append("PINECONE_API_KEY (vector store)")
        if not cls.JWT_SECRET_KEY:
            missing.append("JWT_SECRET_KEY (token signing)")
        if not cls.HOST_PASSWORD:
            missing.append("HOST_PASSWORD (admin account)")

        if missing:
            raise ValueError(
                "Missing required environment variables:\n  - "
                + "\n  - ".join(missing)
                + "\nCopy .env.example to .env and fill these in."
            )

        if cls.JWT_SECRET_KEY and len(cls.JWT_SECRET_KEY) < 32:
            raise ValueError(
                "JWT_SECRET_KEY must be at least 32 characters. Generate one with:\n"
                "  python -c \"import secrets; print(secrets.token_urlsafe(48))\""
            )
        if cls.HOST_PASSWORD and len(cls.HOST_PASSWORD) < cls.MIN_PASSWORD_LENGTH:
            raise ValueError(
                f"HOST_PASSWORD must be at least {cls.MIN_PASSWORD_LENGTH} characters."
            )
        if cls.CHILD_CHUNK_OVERLAP_TOKENS >= cls.CHILD_CHUNK_TOKENS:
            raise ValueError(
                "CHILD_CHUNK_OVERLAP_TOKENS must be smaller than CHILD_CHUNK_TOKENS, "
                "otherwise chunking cannot make progress."
            )
        if cls.PARENT_CHUNK_TOKENS < cls.CHILD_CHUNK_TOKENS:
            raise ValueError(
                "PARENT_CHUNK_TOKENS must be >= CHILD_CHUNK_TOKENS."
            )
