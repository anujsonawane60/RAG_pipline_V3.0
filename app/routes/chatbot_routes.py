"""Chatbot HTTP endpoints.

The ``/ask`` handler no longer contains retrieval or provider logic -- it
authorizes, delegates to the pipeline, and shapes the response. That split is
what makes the pipeline testable by the eval harness without a running server.
"""

import json
import os
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse

from app.auth import get_current_active_user, get_current_user_optional, is_admin
from app.config import Config
from app.models.schemas import (
    AnswerResponse,
    ChatbotCreate,
    QueryRequest,
    RetrievalDiagnostics,
    UploadResponse,
    User,
    VisibilityUpdate,
)
from app.observability import trace
from app.rate_limit import RateLimiter, caller_key
from app.services import llm
from app.services.ingest import (
    SUPPORTED_EXTENSIONS,
    IngestError,
    ingest_document,
    remove_document,
)
from app.services.retrieval import (
    ABSTAIN_MESSAGE,
    RetrievalEngine,
    extract_citations,
)
from app.services.semantic_cache import semantic_cache
from app.services.service_manager import get_service_manager
from app.utils.paths import UnsafePathError, sanitize_filename

router = APIRouter()

_ask_limiter = RateLimiter(
    Config.RATE_LIMIT_ASK_PER_MINUTE, 60, name="questions"
)
_upload_limiter = RateLimiter(
    Config.RATE_LIMIT_UPLOAD_PER_MINUTE, 60, name="uploads"
)

_chatbot_manager = None


def set_chatbot_manager(manager) -> None:
    global _chatbot_manager
    _chatbot_manager = manager


def _manager():
    if _chatbot_manager is None:  # pragma: no cover - wiring error
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chatbot manager is not initialized",
        )
    return _chatbot_manager


# ----------------------------------------------------------- authorization


def _require_chatbot(chatbot_id: str) -> dict:
    manager = _manager()
    record = manager.chatbots.get(chatbot_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chatbot {chatbot_id} not found",
        )
    return record


def _require_owner(chatbot_id: str, current_user: User) -> dict:
    """Owner-or-admin check for mutating and history endpoints."""
    record = _require_chatbot(chatbot_id)
    if is_admin(current_user):
        return record
    if record.get("user_id") != current_user.username:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have permission to access this chatbot",
        )
    return record


def _authorize_ask(chatbot_id: str, current_user: Optional[User]) -> dict:
    """Read access for asking questions: public bots allow anonymous callers."""
    record = _require_chatbot(chatbot_id)
    if record.get("is_public", False):
        return record

    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required for this chatbot",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if is_admin(current_user) or record.get("user_id") == current_user.username:
        return record
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You don't have permission to access this chatbot",
    )


def _engine(chatbot_id: str) -> RetrievalEngine:
    manager = _manager()
    return RetrievalEngine(
        location=manager.location(chatbot_id),
        chunk_store=manager.chunk_store(chatbot_id),
        sparse_store=manager.sparse_store(chatbot_id),
        service_manager=get_service_manager(),
    )


def _resolve_provider(requested: str) -> str:
    provider = (requested or Config.DEFAULT_PROVIDER).strip().lower()
    configured = llm.available_providers()
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No LLM provider is configured on the server",
        )
    if provider not in configured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Provider '{provider}' is not configured. "
                f"Available: {', '.join(configured)}"
            ),
        )
    return provider


# ------------------------------------------------------------------- CRUD


@router.get("/chatbots")
async def list_chatbots(current_user: User = Depends(get_current_active_user)):
    manager = _manager()
    if is_admin(current_user):
        return {"chatbots": manager.get_all_chatbots()}
    return {"chatbots": manager.get_user_chatbots(current_user.username)}


@router.get("/public-chatbots")
async def list_public_chatbots():
    return {"chatbots": _manager().get_public_chatbots()}


@router.get("/providers")
async def list_providers():
    """Which providers the server can actually use.

    The UI previously offered all three unconditionally, so picking one without
    a configured key produced a 400 at question time.
    """
    return {
        "providers": llm.available_providers(),
        "default": Config.DEFAULT_PROVIDER,
    }


@router.post("/chatbot/create")
async def create_chatbot(
    payload: ChatbotCreate,
    current_user: User = Depends(get_current_active_user),
):
    manager = _manager()
    # Admin-created chatbots are unowned (visible to all admins); user-created
    # ones are namespaced under the username.
    user_id = None if is_admin(current_user) else current_user.username

    try:
        result = manager.create_chatbot(payload.name, user_id, payload.is_public)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    # Make sure the shared index exists before the first upload hits it.
    try:
        await get_service_manager().ensure_index()
    except Exception as exc:
        manager.forget_chatbot(result["chatbot_id"])
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not provision vector store: {exc}",
        ) from exc

    return {
        "status": "success",
        "message": f"Chatbot '{payload.name}' created successfully",
        "chatbot_id": result["chatbot_id"],
        "name": payload.name,
        "is_public": payload.is_public,
    }


@router.delete("/chatbot/{chatbot_id}")
async def delete_chatbot(
    chatbot_id: str, current_user: User = Depends(get_current_active_user)
):
    manager = _manager()
    _require_owner(chatbot_id, current_user)
    location = manager.location(chatbot_id)

    # Delete vectors first and report failure. The old code swallowed this
    # error, which silently orphaned a paid Pinecone index on every delete.
    vector_error = None
    try:
        await get_service_manager().delete_namespace(location)
    except Exception as exc:
        vector_error = str(exc)

    result = manager.forget_chatbot(chatbot_id)
    if vector_error:
        result["warning"] = (
            f"Chatbot removed locally, but its vectors could not be deleted: "
            f"{vector_error}"
        )
    return result


@router.get("/chatbot/{chatbot_id}")
async def chatbot_info(
    chatbot_id: str, current_user: User = Depends(get_current_active_user)
):
    _require_owner(chatbot_id, current_user)
    return _manager().get_chatbot_info(chatbot_id)


@router.post("/chatbot/{chatbot_id}/update-visibility")
async def update_chatbot_visibility(
    chatbot_id: str,
    payload: VisibilityUpdate,
    current_user: User = Depends(get_current_active_user),
):
    # Visibility is an admin-only decision: making a chatbot public exposes its
    # documents to unauthenticated callers.
    _require_chatbot(chatbot_id)
    if not is_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only administrators can change chatbot visibility",
        )

    _manager().set_visibility(chatbot_id, payload.is_public)
    return {
        "status": "success",
        "message": f"Chatbot {chatbot_id} visibility updated",
        "is_public": payload.is_public,
    }


# ----------------------------------------------------------------- upload


@router.post("/chatbot/{chatbot_id}/upload", response_model=UploadResponse)
async def upload_file(
    chatbot_id: str,
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_active_user),
):
    manager = _manager()
    _require_owner(chatbot_id, current_user)
    _upload_limiter.enforce(caller_key(request, current_user.username))

    # Sanitize before the name touches a path. The old code used
    # ``file.filename`` directly, so "../../../evil.pdf" escaped the data dir.
    try:
        filename = sanitize_filename(file.filename or "")
    except UnsafePathError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    extension = os.path.splitext(filename)[1].lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only {', '.join(SUPPORTED_EXTENSIONS)} files are allowed",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty"
        )
    if len(contents) > Config.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {Config.MAX_UPLOAD_SIZE_MB}MB limit",
        )

    documents_dir = manager.documents_dir(chatbot_id)
    os.makedirs(documents_dir, exist_ok=True)
    file_path = os.path.join(documents_dir, filename)

    with trace("upload", chatbot=chatbot_id, source=filename) as tr:
        try:
            await get_service_manager().ensure_index(
                manager.location(chatbot_id).index_name
            )
            result = await ingest_document(
                file_bytes=contents,
                filename=filename,
                extension=extension,
                location=manager.location(chatbot_id),
                chunk_store=manager.chunk_store(chatbot_id),
                sparse_store=manager.sparse_store(chatbot_id),
                service_manager=get_service_manager(),
                trace=tr,
            )
        except IngestError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Ingestion failed: {exc}",
            ) from exc

        # Only persist the original file once ingestion succeeded, so a failed
        # upload cannot leave an un-indexed document sitting on disk.
        try:
            with open(file_path, "wb") as fh:
                fh.write(contents)
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Indexed, but could not save the source file: {exc}",
            ) from exc

        manager.add_file_to_chatbot(chatbot_id, filename, result.chunks)
        # The corpus changed, so cached answers are now potentially stale.
        semantic_cache.invalidate(manager.location(chatbot_id).namespace or chatbot_id)
        tr.set(chunks=result.chunks, parents=result.parents)

    return UploadResponse(
        message=(
            f"'{filename}' re-indexed ({result.chunks} chunks)"
            if result.replaced_existing
            else f"'{filename}' indexed ({result.chunks} chunks)"
        ),
        filename=filename,
        chunks=result.chunks,
        parents=result.parents,
        tokens=result.tokens,
        replaced_existing=result.replaced_existing,
        contextualized=result.contextualized,
    )


@router.delete("/chatbot/{chatbot_id}/file/{filename}")
async def delete_file(
    chatbot_id: str,
    filename: str,
    current_user: User = Depends(get_current_active_user),
):
    """Remove one document and every vector derived from it."""
    manager = _manager()
    _require_owner(chatbot_id, current_user)

    try:
        safe_name = sanitize_filename(filename)
    except UnsafePathError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    try:
        deleted = await remove_document(
            filename=safe_name,
            location=manager.location(chatbot_id),
            chunk_store=manager.chunk_store(chatbot_id),
            sparse_store=manager.sparse_store(chatbot_id),
            service_manager=get_service_manager(),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not delete vectors: {exc}",
        ) from exc

    manager.remove_file_from_chatbot(chatbot_id, safe_name)
    semantic_cache.invalidate(manager.location(chatbot_id).namespace or chatbot_id)

    return {
        "status": "success",
        "message": f"Removed '{safe_name}'",
        "vectors_deleted": deleted,
    }


# -------------------------------------------------------------------- ask


async def _run_pipeline(
    chatbot_id: str,
    payload: QueryRequest,
    current_user: Optional[User],
    provider: str,
    tr,
):
    """Shared retrieval + generation path for the JSON and streaming endpoints.

    Returns ``(engine, outcome, history, cache_hit)``.
    """
    manager = _manager()
    engine = _engine(chatbot_id)
    namespace = manager.location(chatbot_id).namespace or chatbot_id

    username = current_user.username if current_user else None
    history = manager.get_chat_history(
        chatbot_id, username=username, session_id=payload.session_id
    )

    cache_hit = None
    if Config.SEMANTIC_CACHE:
        with tr.span("cache_lookup"):
            try:
                # Only cache first turns: a follow-up's meaning depends on
                # history, so a similar-looking query is not the same question.
                if not history:
                    embedding = await get_service_manager().embed_query(
                        payload.query
                    )
                    cache_hit = semantic_cache.lookup(namespace, embedding)
                    if cache_hit is None:
                        tr.set(cache_embedding=embedding)
            except Exception:
                cache_hit = None

    return engine, history, cache_hit, namespace


@router.post("/chatbot/{chatbot_id}/ask", response_model=AnswerResponse)
async def chat_with_bot(
    chatbot_id: str,
    payload: QueryRequest,
    request: Request,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    manager = _manager()
    _authorize_ask(chatbot_id, current_user)
    _ask_limiter.enforce(
        caller_key(request, current_user.username if current_user else None)
    )
    provider = _resolve_provider(payload.model)

    with trace(
        "ask",
        chatbot=chatbot_id,
        provider=provider,
        authenticated=current_user is not None,
    ) as tr:
        engine, history, cache_hit, namespace = await _run_pipeline(
            chatbot_id, payload, current_user, provider, tr
        )

        if cache_hit is not None:
            tr.set(cache="hit")
            return AnswerResponse(
                response=cache_hit.answer,
                citations=cache_hit.citations,
                context_used=[s.get("text", "") for s in cache_hit.context],
                sources=cache_hit.context if payload.include_context else [],
                model_used=cache_hit.model,
                provider=cache_hit.provider,
                trace_id=tr.trace_id,
                diagnostics=RetrievalDiagnostics(
                    cached=True,
                    sources_used=len(cache_hit.context),
                    timings_ms=tr.timings(),
                ),
            )

        try:
            outcome = await engine.retrieve(payload.query, history, tr)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Retrieval failed: {exc}",
            ) from exc

        # Abstain without burning a generation call when nothing cleared the bar.
        if outcome.abstained and not outcome.context:
            tr.set(abstained=True)
            return AnswerResponse(
                response=ABSTAIN_MESSAGE,
                model_used="",
                provider=provider,
                trace_id=tr.trace_id,
                diagnostics=RetrievalDiagnostics(
                    condensed_query=outcome.condensed_query,
                    query_variants=len(outcome.query_variants),
                    candidates=len(outcome.candidates),
                    abstained=True,
                    hybrid=Config.HYBRID_SEARCH,
                    reranked=Config.USE_RERANK,
                    timings_ms=tr.timings(),
                    cost_usd=round(tr.cost_usd, 6),
                ),
            )

        with tr.span("generate", provider=provider):
            try:
                result = await engine.generate(
                    outcome.condensed_query,
                    outcome.context,
                    provider,
                    history,
                    tr,
                )
            except llm.ProviderNotConfigured as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
                ) from exc
            except llm.LLMError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
                ) from exc

        answer = result.text or ABSTAIN_MESSAGE
        citations = extract_citations(answer, outcome.context)
        sources = [block.to_dict() for block in outcome.context]

        manager.save_chat_history(
            chatbot_id,
            payload.query,
            answer,
            username=current_user.username if current_user else None,
            session_id=payload.session_id,
            citations=citations,
        )

        if Config.SEMANTIC_CACHE and not history:
            embedding = tr.attributes.get("cache_embedding")
            if embedding:
                semantic_cache.store(
                    namespace,
                    payload.query,
                    embedding,
                    answer,
                    citations,
                    sources,
                    result.model,
                    provider,
                )
            # Keep the raw vector out of the trace log.
            tr.attributes.pop("cache_embedding", None)

        tr.set(
            sources_used=len(sources),
            top_score=round(outcome.top_score, 4),
            citations=len(citations),
        )

        return AnswerResponse(
            response=answer,
            citations=citations,
            context_used=[block.text for block in outcome.context],
            sources=sources if payload.include_context else [],
            model_used=result.model,
            provider=provider,
            trace_id=tr.trace_id,
            diagnostics=RetrievalDiagnostics(
                condensed_query=outcome.condensed_query,
                query_variants=len(outcome.query_variants),
                candidates=len(outcome.candidates),
                sources_used=len(sources),
                top_score=round(outcome.top_score, 4),
                abstained=outcome.abstained,
                grade=outcome.grade,
                corrective_retries=outcome.retries,
                cached=False,
                hybrid=Config.HYBRID_SEARCH,
                reranked=Config.USE_RERANK,
                timings_ms=tr.timings(),
                cost_usd=round(tr.cost_usd, 6),
                input_tokens=tr.input_tokens,
                output_tokens=tr.output_tokens,
            ),
        )


@router.post("/chatbot/{chatbot_id}/ask/stream")
async def chat_with_bot_stream(
    chatbot_id: str,
    payload: QueryRequest,
    request: Request,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Server-sent events: metadata first, then answer tokens, then citations.

    Retrieval still has to finish before the first token, but generation is
    usually the long pole, so time-to-first-token drops substantially.
    """
    manager = _manager()
    _authorize_ask(chatbot_id, current_user)
    _ask_limiter.enforce(
        caller_key(request, current_user.username if current_user else None)
    )
    provider = _resolve_provider(payload.model)

    async def event_stream():
        def sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        with trace("ask_stream", chatbot=chatbot_id, provider=provider) as tr:
            try:
                engine = _engine(chatbot_id)
                username = current_user.username if current_user else None
                history = manager.get_chat_history(
                    chatbot_id, username=username, session_id=payload.session_id
                )
                outcome = await engine.retrieve(payload.query, history, tr)
            except Exception as exc:
                yield sse("error", {"detail": f"Retrieval failed: {exc}"})
                return

            sources = [block.to_dict() for block in outcome.context]
            yield sse(
                "sources",
                {
                    "sources": sources,
                    "condensed_query": outcome.condensed_query,
                    "abstained": outcome.abstained,
                },
            )

            if outcome.abstained and not outcome.context:
                yield sse("token", {"text": ABSTAIN_MESSAGE})
                yield sse("done", {"citations": [], "trace_id": tr.trace_id})
                return

            pieces: list[str] = []
            try:
                async for piece in engine.generate_stream(
                    outcome.condensed_query, outcome.context, provider, history
                ):
                    pieces.append(piece)
                    yield sse("token", {"text": piece})
            except llm.LLMError as exc:
                yield sse("error", {"detail": str(exc)})
                return

            answer = "".join(pieces).strip() or ABSTAIN_MESSAGE
            citations = extract_citations(answer, outcome.context)

            manager.save_chat_history(
                chatbot_id,
                payload.query,
                answer,
                username=current_user.username if current_user else None,
                session_id=payload.session_id,
                citations=citations,
            )

            yield sse(
                "done",
                {
                    "citations": citations,
                    "trace_id": tr.trace_id,
                    "timings_ms": tr.timings(),
                },
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Stops nginx from buffering the stream into a single response.
            "X-Accel-Buffering": "no",
        },
    )


# ----------------------------------------------------------------- history


@router.get("/chatbot/{chatbot_id}/history")
async def get_chat_history(
    chatbot_id: str,
    session_id: Optional[str] = None,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    """Return the caller's own history only.

    Previously this returned a single shared history per chatbot, so any
    authorized caller could read everyone else's conversations.
    """
    manager = _manager()
    _authorize_ask(chatbot_id, current_user)

    history = manager.get_chat_history(
        chatbot_id,
        username=current_user.username if current_user else None,
        session_id=session_id,
    )
    return {"history": history}


@router.delete("/chatbot/{chatbot_id}/history")
async def clear_chat_history(
    chatbot_id: str,
    session_id: Optional[str] = None,
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    manager = _manager()
    _authorize_ask(chatbot_id, current_user)
    cleared = manager.clear_chat_history(
        chatbot_id,
        username=current_user.username if current_user else None,
        session_id=session_id,
    )
    return {"status": "success", "cleared": cleared}


@router.get("/chatbot/{chatbot_id}/diagnostics")
async def chatbot_diagnostics(
    chatbot_id: str, current_user: User = Depends(get_current_active_user)
):
    """Index and cache state for one chatbot, for debugging retrieval."""
    manager = _manager()
    _require_owner(chatbot_id, current_user)
    location = manager.location(chatbot_id)

    return {
        "chatbot_id": chatbot_id,
        "index_name": location.index_name,
        "namespace": location.namespace,
        "legacy_index": location.is_legacy,
        "chunks": manager.chunk_store(chatbot_id).stats(),
        "sparse_documents": manager.sparse_store(chatbot_id).document_count(),
        "cache_entries": semantic_cache.size(location.namespace or chatbot_id),
        "cache_stats": semantic_cache.stats.to_dict(),
        "retrieval_config": {
            "hybrid_search": Config.HYBRID_SEARCH,
            "rerank": Config.USE_RERANK,
            "rerank_model": Config.RERANK_MODEL,
            "parent_expansion": Config.PARENT_EXPANSION,
            "multi_query": Config.MULTI_QUERY,
            "hyde": Config.USE_HYDE,
            "corrective_rag": Config.CORRECTIVE_RAG,
            "contextual_retrieval": Config.CONTEXTUAL_RETRIEVAL,
            "dense_top_k": Config.DENSE_TOP_K,
            "rerank_top_n": Config.RERANK_TOP_N,
            "relevance_threshold": Config.RELEVANCE_THRESHOLD,
        },
    }
