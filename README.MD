# Multi-LLM RAG Chatbot

A document question-answering platform built around a **measured** retrieval
pipeline: hybrid search, cross-encoder reranking, query rewriting, corrective
grading, abstention, and citation-backed answers — with an evaluation harness
that proves each of those earns its place.

Upload PDFs, DOCX, or text files, then ask questions and get answers that cite
their sources.

---

## What makes the retrieval pipeline worth looking at

Most RAG demos embed the question, take the top 3 chunks by cosine similarity,
and concatenate them. That fails in predictable ways. Here is what runs instead,
and the specific failure each stage addresses.

| Stage | Technique | The failure it fixes |
|---|---|---|
| 1. Condense | Rewrite follow-ups into standalone questions | "What about the second one?" embeds as semantic noise |
| 2. Expand | Multi-query paraphrases, optional HyDE | One phrasing of a question misses differently-worded passages |
| 3. Dense search | Cohere `embed-english-v3.0` over Pinecone | — |
| 4. Sparse search | In-process BM25 | Dense vectors miss exact tokens: error codes, SKUs, surnames, `v3.0` |
| 5. Fuse | Reciprocal Rank Fusion | BM25 scores and cosine similarities aren't on comparable scales |
| 6. Rerank | Cohere `rerank-v3.5` cross-encoder | A single dot product can't judge query–document relevance properly |
| 7. Threshold | Relevance floor + abstention | Returning the top 3 regardless of relevance invites hallucination |
| 8. Parent expansion | Embed small chunks, read the whole section | Precise matching and sufficient context want different chunk sizes |
| 9. Grade | Corrective RAG: judge context, retry once | Weak retrieval silently produces a confident wrong answer |
| 10. Generate | Numbered sources, mandatory `[n]` citations | An unverifiable answer is not much better than a guess |

Ingestion matters just as much:

- **Structure-aware, token-based chunking** with overlap, split on headings and
  paragraphs — not a fixed character count mid-sentence.
- **Contextual retrieval**: each chunk is prefixed with an LLM-written line
  describing its place in the document before embedding, so "the margin rose 3%"
  is findable from "Acme Q3 margin."
- **Page tracking**, so a citation reads `report.pdf, p.12`.

Every stage above is an environment variable. That is deliberate — it is what
makes the ablation study in [`eval/README.md`](eval/README.md) possible.

---

## Measure it, don't trust it

`eval/` runs the real pipeline over a labelled question set and reports
retrieval and generation metrics **separately** — because "wrong answer" has
opposite fixes depending on which one failed.

```bash
# Fast and nearly free: retrieval metrics only, no generation calls
python -m eval.run_eval --chatbot my-bot --retrieval-only

# Save a baseline, change something, then diff against it
python -m eval.run_eval --chatbot my-bot --save eval/results/baseline.json
python -m eval.run_eval --chatbot my-bot --baseline eval/results/baseline.json
```

Retrieval: `recall@k`, `precision@k`, `MRR`, `nDCG@k`, `context_precision`.
Generation: `faithfulness` and `answer_relevance` (LLM-as-judge),
`citation_validity`, `abstention_correct`. Plus `latency_ms` and `cost_usd`,
because a quality win that triples latency is a trade-off, not a victory.

You can ablate any single technique to measure its contribution:

```bash
HYBRID_SEARCH=false USE_RERANK=false MULTI_QUERY=false \
  python -m eval.run_eval --chatbot my-bot --save eval/results/naive.json
```

See [`eval/README.md`](eval/README.md) for how to build a golden set, which
question categories to cover, and the honest limitations of LLM-as-judge
scoring.

---

## Quickstart

### Local

```bash
git clone <your-repo-url>
cd RAG_pipline_V3.0

python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env
# Fill in COHERE_API_KEY, PINECONE_API_KEY, and generate the two secrets:
#   python -c "import secrets; print(secrets.token_urlsafe(48))"

uvicorn main:app --reload
```

Open <http://127.0.0.1:8000/>. API docs at `/docs`, dependency status at
`/health`.

A Cohere key is required even if you answer with OpenAI — Cohere provides the
embeddings and the reranker.

### Docker

```bash
cp .env.example .env    # then fill it in
docker compose up -d --build
```

See [DOCKER_USAGE.md](DOCKER_USAGE.md).

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 232 tests, no API keys needed — externals are stubbed
ruff check app eval tests main.py
```

---

## Architecture

```
main.py                         App factory, lifespan checks, /health
app/
├── config.py                   Every tunable, read from the environment
├── auth.py                     JWT, password hashing, auth dependencies
├── rate_limit.py               Per-caller fixed-window limiter
├── observability.py            Per-request tracing: spans, tokens, cost
├── models/schemas.py           Request/response validation
├── routes/
│   ├── auth_routes.py          Register, login, sessions, user admin
│   └── chatbot_routes.py       Chatbot CRUD, upload, ask, ask/stream
├── services/
│   ├── retrieval.py            The pipeline: condense → fuse → rerank → grade
│   ├── ingest.py               extract → chunk → contextualize → embed → index
│   ├── text_processor.py       Extraction + structure-aware chunking
│   ├── sparse_index.py         BM25, the sparse retrieval channel
│   ├── chunk_store.py          Parent chunks + per-source vector bookkeeping
│   ├── service_manager.py      Pinecone + Cohere access
│   ├── semantic_cache.py       Embedding-similarity answer cache
│   ├── llm.py                  Provider-agnostic completion and streaming
│   ├── chatbot_manager.py      Chatbot lifecycle, per-user chat history
│   └── user_manager.py         Users and authentication
├── utils/
│   ├── paths.py                Sanitization for anything touching the filesystem
│   └── jsonstore.py            Atomic, lock-guarded JSON persistence
static/
├── index.html                  Landing page + public assistant chat
├── auth.html                   Sign in / create account        -> /login
├── chatbot.html                Workspace: assistants, docs, chat -> /chat
├── admin.html                  Assistants, accounts, health    -> /admin
├── css/app.css                 Design tokens + components (no framework)
└── js/
    ├── api.js                  API client, auth, SSE reader, answer formatter
    ├── page-landing.js         Public assistant browsing and chat
    ├── page-auth.js            Sign in / register
    ├── page-chat.js            Workspace
    └── page-admin.js           Admin dashboard
eval/                           The evaluation harness
tests/                          The test suite
```

Retrieval logic lives in `services/`, not in route handlers — which is what lets
the eval harness exercise the real pipeline without a running server.

### Web UI

Four pages, served at `/`, `/login`, `/chat` and `/admin`, built on one shared
stylesheet and one shared client module.

There is no framework and no CDN: no Bootstrap, no icon font, no webfont. Every
asset is served from `/static`, so the UI renders offline and adds no
third-party request to a page load. Icons are inline SVG, injected from a small
map in `api.js`. Dark is the default theme and the choice is remembered.

Two details worth knowing before editing it:

- `formatAnswer()` in `api.js` **escapes before it formats.** Model output can
  echo an uploaded document, so reversing those two steps reintroduces the
  stored-XSS bug listed under Security. Markdown links are restricted to
  `http(s)` for the same reason.
- `streamAsk()` parses SSE frames by hand off a `fetch` body reader, because
  `EventSource` only issues GET requests and cannot send an `Authorization`
  header.

---

## API

### Auth
| Method | Path | Notes |
|---|---|---|
| `POST` | `/register` | Rate limited |
| `POST` | `/token` | OAuth2 password flow → JWT |
| `GET` | `/users/me` | Current user |
| `GET` | `/session` | Opaque session ID for anonymous visitors |
| `GET` | `/users` | Admin only |
| `POST` | `/users/{username}/disable` · `/enable` | Admin only |

### Chatbots
| Method | Path | Notes |
|---|---|---|
| `GET` | `/chatbots` | Yours; admins see all |
| `GET` | `/public-chatbots` | No auth |
| `GET` | `/providers` | Only providers with a configured key |
| `POST` | `/chatbot/create` | |
| `GET` | `/chatbot/{id}` | |
| `DELETE` | `/chatbot/{id}` | Removes vectors too, and reports failure |
| `POST` | `/chatbot/{id}/update-visibility` | Admin only |
| `GET` | `/chatbot/{id}/diagnostics` | Index stats and active retrieval config |

### Documents and questions
| Method | Path | Notes |
|---|---|---|
| `POST` | `/chatbot/{id}/upload` | PDF, DOCX, TXT, MD |
| `DELETE` | `/chatbot/{id}/file/{filename}` | Deletes its vectors exactly |
| `POST` | `/chatbot/{id}/ask` | Answer + citations + diagnostics |
| `POST` | `/chatbot/{id}/ask/stream` | Server-sent events |
| `GET` | `/chatbot/{id}/history` | **Caller's own history only** |
| `DELETE` | `/chatbot/{id}/history` | |

`/ask` returns the answer, resolved `citations`, and a `diagnostics` block
(condensed query, candidate count, top relevance score, whether it abstained,
per-stage timings, token counts, estimated cost).

The streaming endpoint emits a `sources` event first, then `token` events, then
a `done` event with citations and timings.

---

## Configuration

All settings are environment variables; see [`.env.example`](.env.example) for
the annotated list. The ones that change behaviour most:

| Variable | Default | Effect |
|---|---|---|
| `HYBRID_SEARCH` | `true` | BM25 + dense fusion |
| `USE_RERANK` | `true` | Cross-encoder reranking — biggest single quality lever |
| `RERANK_TOP_N` | `6` | Sources shown to the model |
| `RELEVANCE_THRESHOLD` | `0.12` | Noise floor; raise if answers cite junk |
| `ABSTAIN_THRESHOLD` | `0.05` | Refuse rather than guess |
| `CHILD_CHUNK_TOKENS` | `320` | Embedded chunk size (re-upload to apply) |
| `PARENT_CHUNK_TOKENS` | `1400` | Section size fed to the model |
| `CONTEXTUAL_RETRIEVAL` | `true` | Chunk context prefixes (re-upload to apply) |
| `MULTI_QUERY` | `true` | Paraphrase expansion |
| `CORRECTIVE_RAG` | `true` | Grade context, retry once if weak |
| `SEMANTIC_CACHE` | `true` | Serve near-duplicate questions from cache |

Chunking and `CONTEXTUAL_RETRIEVAL` apply at **ingest** time — re-upload your
documents after changing them.

---

## Security

Fixed in this version, each with a regression test in `tests/test_security.py`:

- **Path traversal** — upload filenames and usernames are sanitized and every
  resolved path is verified to stay inside the data directory.
- **Cross-user chat-history leak** — history was keyed by chatbot alone and
  injected into the prompt, so on a public chatbot one visitor's conversation
  became the next visitor's context. It is now partitioned per user, and per
  session for anonymous callers.
- **Stored XSS** — model output was written to `innerHTML` unescaped. Since the
  model echoes uploaded documents, a crafted file could run script in any
  visitor's browser. Content is now escaped before formatting.
- **Privilege escalation surface** — `is_host` is read from storage on every
  request rather than trusted from the token body.
- **Account enumeration** — login failures are indistinguishable, and a missing
  user still costs a hash verification so response timing doesn't leak.
- **No rate limiting** — ask, upload, login, and register are now limited, which
  matters most on public chatbots that accept unauthenticated requests.
- **Leaked default password** — `run-chatbot.sh` printed the admin password.
- **Weak secrets accepted silently** — `JWT_SECRET_KEY` must be ≥32 chars and
  `HOST_PASSWORD` ≥10; the app refuses to start otherwise.
- **Container ran as root** — now a non-root user.

---

## Known limitations

Stated plainly, because knowing where a system stops is part of understanding it.

- **JSON files, not a database.** Writes are atomic and lock-guarded, but the
  lock is process-local, so this is safe for a single Uvicorn worker and not for
  a multi-process deployment. Postgres with `pgvector` is the natural next step.
- **The semantic cache and rate limiter are in-process.** They do not coordinate
  across workers; move them to Redis if you scale out.
- **BM25 runs in-process** and is rebuilt from a JSON corpus on change. Fine for
  thousands of chunks per chatbot, not for millions.
- **Scanned PDFs are rejected** with a clear error rather than ingested as empty.
  OCR is not wired up.
- **Tables are flattened to pipe-delimited text.** Readable, but a dedicated
  table extractor (Docling, Unstructured) would do considerably better.
- **LLM-as-judge is not ground truth.** It is deterministic at temperature 0 and
  prompted to check claims individually, but spot-check verdicts by hand before
  trusting a small delta.
- **A 50-question golden set has wide error bars.** A 2-point move is noise.

---

## License

Add a `LICENSE` file (MIT is a reasonable default) and name it here.
