# Running the RAG Chatbot in Docker

## Prerequisites

- Docker (and Docker Compose for the recommended path)
- A **Cohere** API key — required, it provides both embeddings and reranking
- A **Pinecone** API key — required, the vector store
- At least one generation provider: Cohere (already covered), OpenAI, or
  TogetherAI

## 1. Configure

```bash
cp .env.example .env
```

Fill in the four required values. Generate the two secrets properly:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

| Variable | Requirement |
|---|---|
| `COHERE_API_KEY` | Required |
| `PINECONE_API_KEY` | Required |
| `JWT_SECRET_KEY` | Required, **≥32 characters** |
| `HOST_PASSWORD` | Required, **≥10 characters** |

The app validates these at startup and **refuses to boot** if any is missing or
too weak. That is intentional — the previous version would start with a `None`
signing secret and a default admin password.

`.env.example` documents every other setting (retrieval tuning, chunking,
caching, rate limits) with its default.

## 2. Run

### Docker Compose (recommended)

```bash
docker compose up -d --build
docker compose logs -f
```

### Plain Docker

```bash
docker build -t rag-chatbot:local .

docker run -d \
  --name rag-chatbot \
  -p 8000:8000 \
  --env-file .env \
  -v rag_data:/app/data \
  rag-chatbot:local
```

### Helper script

```bash
./run-chatbot.sh
```

It validates your `.env` before starting and fails fast on placeholder values.

## 3. Verify

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "vector_store": { "index": "rag-chatbot", "reachable": true },
  "providers": ["cohere", "openai"],
  "retrieval": { "hybrid_search": true, "rerank": true }
}
```

`503` with `"status": "degraded"` means Pinecone is unreachable or no provider
is configured. The response body says which.

Then open <http://localhost:8000/> and log in with `HOST_USERNAME` /
`HOST_PASSWORD` from your `.env`.

## Volumes

**One volume now, not three.** Everything persistent lives under `/app/data`:

```
/app/data/
├── chatbots.json              Chatbot registry
├── users.json                 User accounts
└── <chatbot-id>/
    ├── documents/             Uploaded source files
    ├── history/               Per-user chat history (one file per user)
    └── index/
        ├── chunks.json        Parent chunks + per-source vector IDs
        └── sparse_corpus.json BM25 corpus
```

The old `rag_uploaded_files` and `rag_chat_history` volumes are no longer used.

> **`index/` is not a cache.** `chunks.json` holds the parent sections used for
> small-to-big retrieval and the exact vector IDs per source. Lose it and
> answers fall back to small chunks, and deleting a document can no longer
> remove its vectors precisely. Back it up with the rest of `/app/data`.

### Backup

```bash
docker run --rm -v rag_data:/data -v "$(pwd)":/backup alpine \
  tar czf /backup/rag-backup.tar.gz -C /data .
```

### Restore

```bash
docker run --rm -v rag_data:/data -v "$(pwd)":/backup alpine \
  sh -c "rm -rf /data/* && tar xzf /backup/rag-backup.tar.gz -C /data"
```

### Reset everything

```bash
docker compose down -v      # deletes the volume
```

This wipes local data but **not** your Pinecone vectors. Delete the index from
the Pinecone console if you want a truly clean slate.

## Migrating from an earlier version

**Chatbots created before this version keep working.** They were each given
their own Pinecone index; the app detects those records and keeps querying
their original index, while new chatbots share one index with a namespace per
chatbot.

Two caveats:

1. **Legacy chatbots have no parent-chunk store**, so they fall back to child
   chunks. Re-upload their documents to get parent expansion, contextual
   retrieval, and page-level citations.
2. **Legacy chatbots have no BM25 corpus**, so hybrid search is dense-only for
   them until you re-upload.

Old per-chatbot indexes still cost money while idle. List them with:

```bash
docker exec rag-chatbot python -c \
  "from pinecone import Pinecone; import os; \
   print([i.name for i in Pinecone(api_key=os.environ['PINECONE_API_KEY']).list_indexes()])"
```

Re-upload the documents, confirm answers are correct, then delete the stale
indexes from the Pinecone console.

## Operations

### Logs and tracing

With `TRACE_LOG_ENABLED=true` (the default), each request emits one structured
JSON line with a span per pipeline stage:

```bash
docker compose logs -f | grep trace_id
```

Each line carries per-stage latency, token counts, and estimated cost — enough
to answer "where did those four seconds go?" without attaching a profiler.

### Scaling

The rate limiter, semantic cache, and JSON file locks are all **process-local**.
Running multiple Uvicorn workers risks concurrent writes to the same JSON files.
Keep it single-worker until you move state to Postgres and Redis.

### Hardening checklist

- [ ] Set `ALLOWED_ORIGINS` to your real origin — do not leave it as `*`
- [ ] Terminate TLS at a reverse proxy
- [ ] Lower `RATE_LIMIT_ASK_PER_MINUTE` if you expose public chatbots
- [ ] Back up `/app/data` on a schedule
- [ ] Review which chatbots are public: `curl localhost:8000/public-chatbots`

## Troubleshooting

| Symptom | Cause |
|---|---|
| Container exits immediately | A required env var is missing or too weak — check `docker logs` |
| `/health` returns 503 | Pinecone unreachable or no provider key; the body names which |
| "Only .pdf, .docx, .txt, .md allowed" | Unsupported upload type |
| "No extractable text found… likely a scan" | Image-only PDF; needs OCR first |
| Answers always "I cannot find the answer" | Nothing ingested, or `RELEVANCE_THRESHOLD` too high |
| Upload succeeds, answers ignore the document | Chunking/contextual settings changed after ingest — re-upload |
| `429` responses | Rate limit; raise `RATE_LIMIT_ASK_PER_MINUTE` |
| Provider missing from the dropdown | Its API key is not set; `/providers` lists what is configured |
