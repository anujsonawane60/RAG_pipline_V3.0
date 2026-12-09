"""Application entrypoint.

Startup checks now run through FastAPI's lifespan hook, so they happen under
Uvicorn too. Previously they lived in the ``__main__`` block and were skipped
entirely when the app was started with ``uvicorn main:app`` -- which is how the
Dockerfile starts it.
"""

import asyncio
import contextlib
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import Config
from app.auth import set_user_manager
from app.routes.auth_routes import router as auth_router
from app.routes.chatbot_routes import router as chatbot_router, set_chatbot_manager
from app.services import llm
from app.services.chatbot_manager import ChatbotManager
from app.services.semantic_cache import semantic_cache
from app.services.service_manager import get_service_manager
from app.services.user_manager import UserManager

Config.validate_env_vars()

STATIC_DIR = Path(__file__).parent / "static"

chatbot_manager = ChatbotManager()
user_manager = UserManager()


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    """Verify external dependencies before serving traffic."""
    print("Starting Multi-LLM RAG Chatbot API")

    providers = llm.available_providers()
    if not providers:
        print(
            "WARNING: no LLM provider is configured. Ingestion will work, but "
            "every question will fail. Set OPENAI_API_KEY, COHERE_API_KEY, or "
            "TOGETHERAI_API_KEY."
        )
    else:
        print(f"LLM providers available: {', '.join(providers)}")

    try:
        index_name = await get_service_manager().ensure_index()
        print(f"Vector store ready: index '{index_name}'")
    except Exception as exc:
        # Do not hard-exit: the app is still useful for auth and for surfacing
        # the problem through /health, and a transient Pinecone outage should
        # not prevent the container from starting.
        print(f"WARNING: vector store is not ready: {exc}")

    yield

    print("Shutting down")


app = FastAPI(
    title="Multi-LLM RAG Chatbot API",
    description=(
        "Hybrid retrieval (BM25 + dense) with reranking, query rewriting, "
        "corrective grading, and citation-backed answers."
    ),
    version="4.0.0",
    lifespan=lifespan,
)

# CORS. Defaults to localhost rather than "*": a wildcard origin combined with
# allow_credentials is both insecure and rejected by browsers.
_raw_origins = os.getenv("ALLOWED_ORIGINS", "").strip()
if _raw_origins == "*":
    allowed_origins = ["*"]
    allow_credentials = False
    print("WARNING: ALLOWED_ORIGINS=* disables credentialed cross-origin requests.")
elif _raw_origins:
    allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]
    allow_credentials = True
else:
    allowed_origins = [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

set_chatbot_manager(chatbot_manager)
set_user_manager(user_manager)

app.include_router(auth_router)
app.include_router(chatbot_router)


def _serve_html(name: str) -> HTMLResponse:
    path = STATIC_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"{name} not found")
    return HTMLResponse(path.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
async def root():
    return _serve_html("index.html")


@app.get("/admin", response_class=HTMLResponse)
async def admin_dashboard():
    return _serve_html("admin.html")


@app.get("/chat", response_class=HTMLResponse)
async def chat_page():
    return _serve_html("chatbot.html")


@app.get("/login", response_class=HTMLResponse)
async def login_page():
    """Clean URL for the sign-in page.

    The pages used to link straight at /static/auth.html, which leaks the
    asset layout into the address bar and breaks if the mount ever moves.
    """
    return _serve_html("auth.html")


@app.get("/health")
async def health():
    """Liveness plus dependency status, for container orchestration."""
    service_manager = get_service_manager()
    vector_ok = False
    vector_error = None
    try:
        vector_ok = await asyncio.get_running_loop().run_in_executor(
            None, service_manager.index_exists, Config.PINECONE_INDEX
        )
    except Exception as exc:
        vector_error = str(exc)

    status_text = "ok" if vector_ok and llm.available_providers() else "degraded"
    body = {
        "status": status_text,
        "vector_store": {
            "index": Config.PINECONE_INDEX,
            "reachable": vector_ok,
            **({"error": vector_error} if vector_error else {}),
        },
        "providers": llm.available_providers(),
        "cache": semantic_cache.stats.to_dict(),
        "retrieval": {
            "hybrid_search": Config.HYBRID_SEARCH,
            "rerank": Config.USE_RERANK,
            "contextual_retrieval": Config.CONTEXTUAL_RETRIEVAL,
        },
    }
    return JSONResponse(body, status_code=200 if status_text == "ok" else 503)


if __name__ == "__main__":
    import uvicorn

    # Bind to 0.0.0.0 by default so the same command works inside Docker. The
    # old code hardcoded 127.0.0.1 here while the Dockerfile used 0.0.0.0 --
    # the two disagreed.
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("RELOAD", "false").lower() in {"1", "true", "yes"}

    uvicorn.run("main:app", host=host, port=port, reload=reload)
