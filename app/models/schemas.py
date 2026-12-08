"""Pydantic request and response models.

Request bodies are validated here rather than read with ``await request.json()``
and ``data.get(...)``, which is how the original let an unbounded query string
or a missing field reach the pipeline.
"""

from typing import Optional

from pydantic import BaseModel, Field, field_validator

from app.config import Config


# ------------------------------------------------------------------- users


class User(BaseModel):
    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    disabled: Optional[bool] = False
    is_host: Optional[bool] = False


class UserInDB(User):
    hashed_password: str


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    email: str = Field(max_length=254)
    password: str = Field(min_length=8, max_length=256)
    full_name: Optional[str] = Field(default=None, max_length=120)

    @field_validator("email")
    @classmethod
    def _basic_email_shape(cls, value: str) -> str:
        # Deliberately permissive: enough to reject obvious junk without
        # pretending to validate deliverability.
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("Email address is not valid")
        return value.strip()


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: Optional[str] = None
    is_host: Optional[bool] = False


# ---------------------------------------------------------------- chatbots


class ChatbotCreate(BaseModel):
    name: str = Field(min_length=1, max_length=48)
    is_public: bool = False


class VisibilityUpdate(BaseModel):
    is_public: bool


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    model: str = Field(default="")
    # Opaque key that partitions chat history for anonymous callers on public
    # chatbots. Authenticated callers are keyed by username and this is ignored.
    session_id: Optional[str] = Field(default=None, max_length=64)
    # Per-request escape hatch for the UI's "show me the sources" toggle.
    include_context: bool = False

    @field_validator("query")
    @classmethod
    def _bounded_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query cannot be empty")
        if len(stripped) > Config.MAX_QUERY_LENGTH:
            raise ValueError(
                f"Query exceeds {Config.MAX_QUERY_LENGTH} characters"
            )
        return stripped

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "model": "cohere",
                    "query": "What is the refund window?",
                    "include_context": True,
                }
            ]
        }
    }


class Citation(BaseModel):
    number: int
    source: str
    citation: str
    page: Optional[int] = None
    heading: Optional[str] = None
    score: Optional[float] = None


class RetrievalDiagnostics(BaseModel):
    """What the pipeline actually did. Returned so quality is inspectable."""

    condensed_query: Optional[str] = None
    query_variants: int = 0
    candidates: int = 0
    sources_used: int = 0
    top_score: Optional[float] = None
    abstained: bool = False
    grade: Optional[str] = None
    corrective_retries: int = 0
    cached: bool = False
    hybrid: bool = False
    reranked: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)
    cost_usd: Optional[float] = None
    input_tokens: int = 0
    output_tokens: int = 0


class AnswerResponse(BaseModel):
    status: str = "success"
    response: str
    citations: list[Citation] = Field(default_factory=list)
    # Retained under its original name so the existing frontend keeps working.
    context_used: list[str] = Field(default_factory=list)
    sources: list[dict] = Field(default_factory=list)
    model_used: str = ""
    provider: str = ""
    trace_id: Optional[str] = None
    diagnostics: Optional[RetrievalDiagnostics] = None


class UploadResponse(BaseModel):
    status: str = "success"
    message: str
    filename: str
    chunks: int
    parents: int
    tokens: int
    replaced_existing: bool = False
    contextualized: bool = False
