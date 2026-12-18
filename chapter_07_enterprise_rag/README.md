# Chapter 7: Agentic routing, semantic caching, and query rewriting

Companion code for **Chapter 7** of *Build an Advanced RAG Application (From Scratch)*.

Chapter 6's pipeline searches one collection with the question exactly as typed. This chapter puts three components around it: a router that picks the source, a semantic cache that reuses answers to questions already asked, and a rewriter that turns follow-ups and compound questions into searchable ones. It then combines them in one async pipeline and compares the result with a ReAct agent that can search more than once.

> [!NOTE]
> Adapted from Modules 3 and 4 of [hamzafarooq/multi-agent-course](https://github.com/hamzafarooq/multi-agent-course). The documents in `data/` are the same ones that course used.

## Modules

| Section | Module | What it does |
|---|---|---|
| 7.2 | [agentic_router.py](agentic_router.py) | One-shot router (gpt-5.4-mini picks `OPENAI_DOCS`, `10K_FILINGS`, or `WEB_SEARCH`), the embedding-router baseline, filtered retrieval, and grounded answers with citations |
| 7.3 | [semantic_cache.py](semantic_cache.py) | FAISS cache over question embeddings; a hit needs cosine similarity >= 0.90 and the same companies, years, and quarters; time-sensitive questions skip it |
| 7.4 | [query_rewriter.py](query_rewriter.py) | Rewrites a follow-up into a standalone question from the last three turns; decomposes compound questions into sub-questions |
| 7.5 | [enterprise_pipeline.py](enterprise_pipeline.py) | Cache check, rewrite, decompose, then route and retrieve every sub-question concurrently with `asyncio.gather` |
| 7.6 | [react_agent.py](react_agent.py) | ReAct loop (Thought, Action, Observation) with `search_10k`, `search_openai_docs`, `search_web`, and `calculator` tools |
| | [ingest.py](ingest.py), [build_index.py](build_index.py) | PDF/HTML extraction, chunking, embedding, and the on-disk Qdrant collections |
| | [llm.py](llm.py) | Chat calls through Chapter 5's client, with a per-run count of calls, tokens, and cost |

## Data

| File | Contents | Collection |
|---|---|---|
| `openai_agents_guide.pdf` | OpenAI, *A Practical Guide to Building Agents* | `openai_docs` |
| `lyft_10k_2020.pdf`, `lyft_10k_2021.pdf`, `lyft_10k_2022.pdf` | Lyft Form 10-K, fiscal 2020-2022 | `filings_10k` |
| `uber_10k_2021.htm` | Uber Form 10-K from SEC EDGAR, fiscal 2021 | `filings_10k` |

Every chunk carries its source, company, fiscal year, and page, so a 10-K search can be filtered to one filing and an answer can cite where a figure came from.

**Pipeline:** PyMuPDF (PDF) or a small HTML-to-text pass (Uber's filing) -> Chapter 6's `simple_recursive_split` (1,134 characters, 142 overlap) -> `nomic-embed-text-v1.5` (768-dim, normalized) -> Qdrant, cosine distance, stored in `data/qdrant/`. The result is 45 chunks from the guide and 3,731 from the filings.

The labeled test sets used in the chapter's measurements:

| File | Used for |
|---|---|
| `data/routing_questions.json` | 40 questions with their correct route, marked clear or hard (table 7.2) |
| `data/cache_pairs.json` | 20 paraphrase pairs and 20 near misses that differ in year, quarter, company, or metric (section 7.3) |
| `data/golden_questions.json` | 34 questions (16 single-fact, 8 compound, 8 chained, 2 that need the web) with the facts a correct answer must state (sections 7.2.3, 7.4, 7.6) |

## Run it

```bash
conda activate advanced-rag
cd chapter_07_enterprise_rag
python build_index.py        # first time only; a few minutes on CPU, faster on Apple silicon
jupyter lab notebook.ipynb
```

The notebook builds the index itself if `data/qdrant/` is missing. Its model-calling cells cost a few cents in total; the two larger evaluation cells are off unless you set `RUN_EVALS = True`.

`Manuscript/ch07/verify_ch7.py` reproduces every number in the chapter. It caches model results in `data/cache/verify/`, so a rerun only pays for work it has not done.

### Keys (in `.env` at the repo root)

| Key | Required? | Used for |
|---|---|---|
| `OPENAI_API_KEY` (or `LLM_API_KEY`) | yes | Router, rewriter, decomposer, answers, ReAct |
| `SERPAPI_KEY` | optional | Real results for the `WEB_SEARCH` route. Without it, web search returns an empty, labeled result |

### Troubleshooting

`torch` and `faiss` each ship an OpenMP runtime. On macOS, loading both in one process can crash the kernel unless `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` are set before either is imported; the notebook's first cell sets both.
