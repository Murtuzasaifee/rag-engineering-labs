# Advanced RAG — Module 11

Five beginner-friendly Jupyter notebooks on the machinery behind modern RAG
systems: vector quantization, exact & semantic caching, and the three
"advanced RAG" control patterns (Self-RAG, CRAG, Adaptive RAG) as small
LangGraph graphs.

Every notebook is **self-contained** — no packages, no test suites, no
configuration profiles. Each one is runnable top to bottom in a fresh
environment.

## The notebooks

| # | notebook | what it teaches |
|---|----------|-----------------|
| 01 | `01_vector_quantization_beginner.ipynb` | Why vectors eat RAM; Scalar / Product / Binary quantization built by hand in NumPy, then for real in Qdrant — measured recall and server RAM |
| 02 | `02_semantic_cache_beginner.ipynb` | Exact vs semantic caching with Redis + RedisVL; cache-aside logic, similarity thresholds, TTL — measured hits and time saved |
| 03 | `03_self_rag_beginner.ipynb` | Self-RAG: a LangGraph graph where the LLM critiques its own draft against the sources and abstains if unsupported |
| 04 | `04_corrective_rag_beginner.ipynb` | CRAG: grade the retrieved documents, fall back to web search (a labeled stand-in) when they are irrelevant |
| 05 | `05_adaptive_rag_beginner.ipynb` | Adaptive RAG: route each question first — answer directly, retrieve, or decline — with `add_conditional_edges` |

Suggested order is the numbering: 01–02 build the retrieval-and-cost intuition
that 03–05 spend.

## Prerequisites

- **Python 3.10+** with Jupyter
- **Docker** (for notebooks 01 and 02)
- **An OpenAI API key** (notebooks 02–05 make live LLM/embedding calls;
  notebook 01 needs no key)
- **A Tavily API key** (notebook 04's web-search fallback; free tier,
  from [tavily.com](https://www.tavily.com/))

## Quickstart

```bash
# 1. start the two servers notebooks 01 and 02 talk to (Qdrant + Redis)
docker compose up -d

# 2. install the Python dependencies
pip install -r requirements.txt

# 3. put your keys in a local .env file (it is gitignored)
cp .env.example .env
#    ...then edit .env and paste your OPENAI_API_KEY and TAVILY_API_KEY

# 4. open any notebook and run all cells, top to bottom
jupyter notebook
```

Ports: Qdrant on `localhost:6335`, Redis on `localhost:16380` — chosen to avoid
colliding with any local Qdrant/Redis you may already have.

## Notes

- The notebooks ship **with their executed outputs** as sample results. Every
  number is measured live from the servers/LLM, so your run will be close to
  but not exactly the same as the samples — that is expected and part of the
  lesson.
- The notebooks read their keys from a `.env` file next to them (via
  `python-dotenv`): `cp .env.example .env` and fill in your keys.
- Notebook 04's "web search" calls the **real Tavily search API** — keep its
  usage modest to stay on the free tier.
- The embedding model used in notebooks 02 and 04
  (`redis/langcache-embed-v2`) downloads once on first run and is cached on
  your machine afterwards.
