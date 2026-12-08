# Evaluation harness

Without this, no claim about retrieval quality in this repo is verifiable. With
it, every config change produces a number you can put on a resume and defend in
an interview.

## Why retrieval and generation are measured separately

A single end-to-end score cannot distinguish two completely different failures:

| Symptom | `recall@5` | `faithfulness` | Diagnosis |
|---|---|---|---|
| Wrong answer | low | high | Retrieval never found the evidence — fix chunking, hybrid search, reranking |
| Wrong answer | high | low | Evidence was there; the model ignored it — fix the prompt or the model |
| Confident nonsense | low | low | Both broken, and nothing is abstaining — raise `RELEVANCE_THRESHOLD` |

They have opposite fixes, so they need separate numbers.

## Building a golden set

This is the only genuinely laborious part, and it is also the part that makes
the project credible. Budget two to three hours for 50–100 questions.

1. Pick 5–15 real documents and ingest them into one chatbot.
2. Write questions a real user would ask. Copy
   `golden_set.example.json` to `golden_set.json` and fill it in.
3. For each question record:
   - `relevant_sources` — which files contain the answer
   - `answer_fragments` — short strings that must appear in correct context
     (numbers, codes, names; avoid long sentences, which never match verbatim)
   - `should_abstain: true` for questions the corpus genuinely cannot answer

**Include unanswerable questions.** Aim for 15–20% of the set. A pipeline that
answers everything scores beautifully on recall and is dangerous in production;
`abstention_correct` is what catches that.

Cover these categories deliberately, because each stresses a different part of
the pipeline:

| Category | What it tests |
|---|---|
| Single-hop factual | Baseline retrieval |
| Exact-term (codes, SKUs, names) | BM25 / the sparse channel |
| Paraphrased wording | Dense embeddings |
| Multi-hop / comparison | Query decomposition, `RERANK_TOP_N` |
| Table or numeric lookup | Chunking and extraction |
| Out-of-scope | Abstention |
| Plausible-but-absent | Abstention under pressure — the hardest case |

## Running it

```bash
# Fast and nearly free: retrieval metrics only, no generation
python -m eval.run_eval --chatbot my-bot --retrieval-only

# Full run with LLM-as-judge scoring
python -m eval.run_eval --chatbot my-bot

# Save a baseline before you change anything
python -m eval.run_eval --chatbot my-bot --save eval/results/baseline.json

# Compare after a change
python -m eval.run_eval --chatbot my-bot --baseline eval/results/baseline.json
```

## Measuring one technique's contribution

Every retrieval knob is an environment variable precisely so you can ablate it
without touching code. Run each configuration, save it, and diff.

```bash
# The original pipeline's behaviour, for reference
HYBRID_SEARCH=false USE_RERANK=false PARENT_EXPANSION=false \
  MULTI_QUERY=false CORRECTIVE_RAG=false CONTEXTUAL_RETRIEVAL=false \
  RERANK_TOP_N=3 \
  python -m eval.run_eval --chatbot my-bot --save eval/results/naive.json

# Add reranking only
HYBRID_SEARCH=false MULTI_QUERY=false CORRECTIVE_RAG=false \
  python -m eval.run_eval --chatbot my-bot \
  --baseline eval/results/naive.json --save eval/results/rerank.json

# Add hybrid search on top
MULTI_QUERY=false CORRECTIVE_RAG=false \
  python -m eval.run_eval --chatbot my-bot \
  --baseline eval/results/rerank.json --save eval/results/hybrid.json
```

Note that `CONTEXTUAL_RETRIEVAL` and the chunking variables only take effect at
**ingest** time — re-upload the corpus after changing them, or you are measuring
the old index.

The resulting table of deltas is the single most useful artifact here. It is
what lets you answer "why did you add reranking?" with a number instead of
"it's a best practice."

## Metrics reference

**Retrieval**

| Metric | Meaning |
|---|---|
| `recall@k` | Share of relevant sources appearing in the top k. The headline number. |
| `precision@k` | Share of the top k that is relevant — how much noise reaches the model. |
| `hit@k` | Did *any* relevant source make the top k. |
| `mrr` | 1/rank of the first relevant hit. Sensitive to ordering, unlike recall. |
| `ndcg@k` | Rank-discounted relevance. |
| `context_precision` | Share of retrieved blocks containing an expected fragment. |
| `context_recall` | Did the context contain the answer fragments at all. |

**Generation**

| Metric | Meaning |
|---|---|
| `faithfulness` | Share of answer claims supported by the retrieved context (LLM judge). The anti-hallucination metric. |
| `answer_relevance` | Does the answer address the question (LLM judge). |
| `judged_correct` | Judge's verdict against the expected answer. |
| `answer_fragment_match` | Deterministic substring check. Pairs with the judge; a correct paraphrase scores 0 here. |
| `citation_validity` | Share of `[n]` markers pointing at a real source. Catches invented citations. |
| `cited_any` | Did the answer cite anything at all. |
| `abstention_correct` | Did the pipeline refuse exactly when it should have. |

**Operational**

`latency_ms` and `cost_usd` per question. Quality improvements that triple
latency are a trade-off, not a win — track both.

## CI

`.github/workflows/ci.yml` runs the unit tests on every push. The eval job is
opt-in (`workflow_dispatch`) because it needs live API keys and spends money;
wire it into your pipeline with:

```bash
python -m eval.run_eval --chatbot ci-bot --retrieval-only \
  --fail-under 0.85 --fail-metric recall@5
```

## Honest limitations

- **The judge is an LLM.** It is reproducible at temperature 0 and prompted to
  check claims individually, but it is not ground truth. Spot-check 10 verdicts
  by hand before trusting a small delta.
- **Retrieval metrics are scored at source granularity**, not chunk granularity,
  because labelling chunk IDs by hand is impractical and chunk IDs change
  whenever you re-chunk. `context_precision` is the finer-grained proxy.
- **A 50-question set has wide error bars.** A 2-point move is noise; a 10-point
  move is real. Report the size of your set alongside the numbers.
