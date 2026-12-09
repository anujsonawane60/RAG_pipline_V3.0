# Changelog

## 4.1.0 — Front-end rebuild

The four pages were Bootstrap 5 from a CDN, with each page carrying its own
copy of the CSS and JavaScript inline. Shared logic had been pasted three
times, so a fix to one page silently left the others behind. This replaces all
of it.

### No framework, no CDN

Bootstrap, the icon font and the webfont are gone. In their place:

- `static/css/app.css` — a token-driven design system: colour, spacing, radius
  and type scales, then components (buttons, inputs, cards, tables, badges,
  switches, modals, toasts, skeletons, empty states, the chat thread and the
  three-pane app shell).
- `static/js/api.js` — one client shared by every page: typed endpoint
  wrappers, token storage, the SSE reader, the answer formatter, toasts and
  dialogs.
- One script per page: `page-landing.js`, `page-auth.js`, `page-chat.js`,
  `page-admin.js`.

Every asset is served from `/static`, so the UI renders offline and adds no
third-party request to a page load. Icons are inline SVG injected from a map in
`api.js`. Dark is the default theme, light is a toggle, and the choice is
remembered. The theme is applied before first paint, so there is no flash of
the wrong one.

### Pages

- **`/`** — landing page: what the pipeline does, the ten retrieval stages, and
  a browser for public assistants that opens a real streaming chat without an
  account.
- **`/login`** — new clean route for `auth.html`. The pages used to link at
  `/static/auth.html`, which put the asset layout in the address bar. Sign-in
  and registration are one page, and registration signs you straight in.
- **`/chat`** — a three-pane workspace: assistants, the conversation, and a
  side panel with documents (drag-and-drop upload, per-file chunk and token
  counts) and live retrieval diagnostics. Replaces the single long page.
- **`/admin`** — KPIs, service health read from `/health`, assistant visibility
  and deletion, and account enable/disable. A non-admin now sees clear notices
  instead of a wall of 403 errors.

### Behaviour the old UI did not have

- **Streaming answers.** `/ask/stream` existed but no page called it; answers
  appeared all at once after a long wait. `streamAsk()` now parses SSE frames
  off a `fetch` body reader — `EventSource` cannot be used because it only
  issues GET and cannot send an `Authorization` header — and tokens appear as
  they arrive, with a stop button.
- **Clickable citations.** A `[n]` marker is now a chip that scrolls to and
  highlights the matching source row.
- **Honest provider list.** The model dropdown is populated from `/providers`,
  so an unconfigured provider is no longer offered and then rejected at
  question time.
- **Assistant deletion from the workspace**, not only from the admin page —
  owners were always permitted to, but had no way to do it.
- Shareable `/chat?bot=<id>` links, `Ctrl`/`Cmd`+`K` to focus the composer,
  a mobile drawer layout, `prefers-reduced-motion` support, and a print
  stylesheet that keeps the transcript and drops the furniture.

### The XSS fix is preserved, and tested

`formatAnswer()` still escapes **before** it formats; reversing those two steps
reintroduces the stored-XSS bug from 4.0.0, which is noted in the source and in
the README. Markdown links are restricted to `http(s)`, so a `javascript:` URL
renders as inert text. Fenced code is parked behind `NUL` placeholders while
markdown is applied, and `escapeHtml()` strips `NUL` from input first so the
placeholders cannot be forged from a document.

Verified against 20 payloads — `<script>`, `<img onerror>`, `<svg onload>`,
`javascript:` links, markup nested inside bold, headings, lists and code
fences, and forged placeholders — by parsing the generated HTML and checking
every live tag against a whitelist. All inert, with markdown and citation chips
still rendering. 11 new tests in `tests/test_api.py` cover the four page routes,
the six front-end assets, and the absence of any CDN reference.

---

## 4.0.0 — Retrieval rewrite, security fixes, evaluation harness

The previous version was a well-structured CRUD app around a textbook-naive
retrieval pipeline: embed the raw question, take `top_k=3` by cosine similarity,
concatenate, generate. This release rewrites the retrieval core, fixes several
genuine security bugs, and adds the measurement apparatus that makes any
quality claim checkable.

**306 tests, lint clean.** External services are stubbed, so the suite needs no
API keys.

---

### Security fixes

Each has a regression test in `tests/test_security.py`.

- **Path traversal in uploads.** `UploadFile.filename` went straight into
  `os.path.join`, so `../../../evil.pdf` passed the extension check and wrote
  outside the data directory. Filenames are now sanitized (`app/utils/paths.py`)
  and every resolved path is verified to stay inside its base via `safe_join`.
- **Path traversal via usernames.** Usernames were only length-checked, then
  interpolated into `chatbot_id` and into `os.makedirs`. Now charset-validated.
- **Cross-user chat-history leak.** History was keyed by `chatbot_id` alone and
  injected into the prompt. On a *public* chatbot, every visitor's questions and
  answers became context for the next visitor's query. History is now
  partitioned per user, and per opaque session for anonymous callers.
- **Stored XSS in both chat UIs.** Model output was written to `innerHTML`
  unescaped. Since the model echoes uploaded documents, a crafted file could run
  script in any visitor's browser — including on the unauthenticated page.
  Content is now escaped *before* formatting.
- **Privilege flag trusted from the token.** `is_host` is now re-read from
  storage on every request, so revoking admin takes effect immediately.
- **Account enumeration.** Login failures are now indistinguishable, and a
  missing user still costs a hash verification so timing doesn't leak.
- **Provider errors echoed upstream response bodies** (request IDs, partial key
  echoes) to the client. Now logged server-side, summarized for the caller.
- **No rate limiting** anywhere. Ask, upload, login, and register are now
  limited per caller — most important on public chatbots, which accept
  unauthenticated requests that spend money.
- **`run-chatbot.sh` printed the admin password** to the terminal.
- **Weak secrets accepted silently.** `JWT_SECRET_KEY` must now be ≥32 chars and
  `HOST_PASSWORD` ≥10; startup fails otherwise.
- **Container ran as root.** Now a non-root user, with a multi-stage build.

### Correctness fixes

- **Ingestion failed on any real document.** Every chunk was sent to Cohere in
  one embed call, which caps at 96 texts. Now batched with retry.
- **Re-uploading a file left stale vectors forever.** IDs were
  `f"{filename}-{i}"`, so a shorter second version left the old tail in the
  index, still matching queries. Vector IDs are now derived from a stable source
  key and the previous generation's IDs are deleted explicitly — necessary
  because serverless Pinecone cannot delete by metadata filter.
- **One Pinecone index per chatbot** exhausted the index quota at ~5 chatbots,
  cost money per idle index, and took seconds to provision. Now one shared index
  with a namespace per chatbot. **Existing chatbots keep working** — records
  without a namespace are still served from their original index.
- **Index-deletion failures were swallowed**, silently orphaning paid resources.
  Now reported in the delete response.
- **Non-atomic JSON writes.** Concurrent requests could truncate the registry,
  and a crash mid-write reset state to `{}`. Writes are now atomic
  (temp file + `os.replace`) and lock-guarded, with corrupt files quarantined
  rather than overwritten. Includes a retry for the Windows case where a
  concurrent reader blocks the replace.
- **Shallow-copied default documents** were shared across store instances, so
  one chatbot's index bookkeeping could appear in another's.
- **`contents.decode("utf-8")` crashed** on any non-UTF8 text file. Now tries
  several encodings.
- **Corrupt PDFs ingested as success** with zero chunks; extraction failures
  returned `""`. Now raise with an actionable message, and scanned PDFs are
  identified as needing OCR.
- **Startup checks never ran under Uvicorn** — they lived in `__main__`, which
  the Dockerfile's `CMD` bypasses. Now in a lifespan hook.
- **`main.py` bound `127.0.0.1`** while the Dockerfile used `0.0.0.0`.
- **bcrypt ran on every authenticated request** to hash a throwaway admin
  placeholder. Removed.
- **Blocking HTTP in async handlers** for OpenAI and Cohere stalled the event
  loop. All provider calls are now async.
- Deprecated `PyPDF2` → `pypdf`; `gpt-3.5-turbo` → `gpt-4o-mini`;
  `Mistral-7B-Instruct-v0.2` → `Llama-3.3-70B-Instruct-Turbo`.

### Retrieval pipeline

| Stage | Added | Fixes |
|---|---|---|
| Query condensation | Rewrite follow-ups into standalone questions | "What about the second one?" embedded as noise while pasted history made the answer *look* coherent |
| Multi-query + HyDE | Paraphrase expansion, optional hypothetical-answer probe | One phrasing misses differently-worded passages |
| Hybrid search | In-process BM25 fused with dense via Reciprocal Rank Fusion | Dense vectors miss exact tokens: error codes, SKUs, surnames, `v3.0` |
| Reranking | Cohere `rerank-v3.5` cross-encoder | A single dot product can't properly judge query–document relevance |
| Thresholding | Relevance floor + explicit abstention | `top_k=3` regardless of relevance handed the model noise and invited hallucination |
| Parent expansion | Embed small chunks, feed the model the whole section | Precise matching and sufficient context want different chunk sizes |
| Corrective RAG | Grade the context, retry once with a better query | Weak retrieval silently produced confident wrong answers |
| Citations | Numbered sources, mandatory `[n]`, invalid markers dropped | Answers were unverifiable |

Hybrid search also means a Pinecone outage degrades to BM25 instead of failing,
and reranking failure falls back to fusion order rather than erroring.

### Ingestion

- **Structure-aware, token-based chunking** with overlap, split on headings and
  paragraphs. The old chunker used 500 *characters* (~125 tokens) with **zero
  overlap**, so a fact spanning a boundary was permanently unretrievable.
- **Parent/child chunks** for small-to-big retrieval.
- **Contextual retrieval** — an LLM-written line describing each chunk's place
  in its document is prepended before embedding.
- **Page and heading tracking**, so citations read `report.pdf, p.12`.
- **DOCX tables** are flattened to pipe-delimited rows instead of dropped.
- Uploads are only saved to disk *after* indexing succeeds.

### New capabilities

- **Evaluation harness** (`eval/`) — golden-set runner reporting retrieval
  metrics (`recall@k`, `precision@k`, `MRR`, `nDCG@k`, `context_precision`) and
  generation metrics (`faithfulness`, `answer_relevance`, `citation_validity`,
  `abstention_correct`) **separately**, plus latency and cost. Supports baseline
  diffing and `--fail-under` for CI gating. Every retrieval knob is an env var
  specifically so techniques can be ablated and measured.
- **SSE streaming** (`POST /chatbot/{id}/ask/stream`) — sources first, then
  tokens, then citations and timings.
- **Semantic answer cache** — embedding-similarity matching, per-namespace,
  TTL and capacity bounded, invalidated on ingest.
- **Per-request tracing** — one structured JSON line per request with a span per
  pipeline stage, token counts, and estimated cost.
- **`/health`** reporting vector-store reachability and configured providers;
  **`/providers`** so the UI only offers providers that have keys;
  **`/chatbot/{id}/diagnostics`** for index stats and active retrieval config;
  **`/session`** for anonymous history partitioning;
  **`DELETE /chatbot/{id}/file/{filename}`** to remove a document's vectors;
  **`DELETE /chatbot/{id}/history`**; user enable/disable admin endpoints.
- **Frontend**: citation chips with a source list, a diagnostics line
  (sources, top score, latency, cost), provider dropdown populated from the
  server, and session-scoped history.

### Breaking changes

- **Volumes consolidated.** Everything lives under `/app/data`;
  `rag_uploaded_files` and `rag_chat_history` are unused.
- **`GET /chatbot/{id}/history` returns only the caller's own history.** This is
  the privacy fix, not a regression.
- **Request bodies are validated.** `/chatbot/create` and `/update-visibility`
  now reject malformed payloads with 422 instead of silently defaulting.
- **`CHUNK_SIZE` replaced** by `CHILD_CHUNK_TOKENS` / `PARENT_CHUNK_TOKENS` /
  `CHILD_CHUNK_OVERLAP_TOKENS` (tokens, not characters).
- **CORS defaults to localhost** rather than `*`.
- **Legacy chatbots** keep their own index and keep working, but have no parent
  store and no BM25 corpus — re-upload their documents to get parent expansion,
  contextual retrieval, page citations, and hybrid search.

### Known limitations

Still JSON files rather than Postgres; the lock is process-local, so this is
safe for one Uvicorn worker, not for multiple. The cache and rate limiter are
also in-process. BM25 runs in-process. Scanned PDFs need OCR. Tables are
flattened rather than parsed structurally. See the README's "Known limitations".

---

## 2026-04-07 — Modularization and initial security pass

### Security
- Moved hardcoded admin credentials to `.env`; server refuses to start without them
- Added `JWT_SECRET_KEY` validation on startup
- Fixed XSS in the admin and auth HTML via `escapeHtml()`
- Removed token logging from the auth flow
- CORS origins configurable via `ALLOWED_ORIGINS`

### Architecture
Split a 1462-line `main.py` into `app/config.py`, `app/auth.py`,
`app/models/schemas.py`, `app/services/*`, and `app/routes/*`.

### Performance
- `ServiceManager` caching instead of per-request initialization
- Async `httpx` for TogetherAI
- Added a server-side 10MB upload limit
