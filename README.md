<div align="center">

# RAG Engineering Labs

**Hands-on Jupyter notebooks exploring how production RAG systems compress vectors, cache semantics, and catch their own mistakes.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-1.20.4-DC244C?style=flat-square)
![Redis](https://img.shields.io/badge/Redis-8.4.10-DC382D?style=flat-square&logo=redis&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0+-1C3C3C?style=flat-square)
![MeshAPI / OpenAI](https://img.shields.io/badge/LLM-MeshAPI_%7C_OpenAI-10A37F?style=flat-square)
![Tavily](https://img.shields.io/badge/Search-Tavily-4F46E5?style=flat-square)

</div>

---

## Overview

Most RAG tutorials stop at *embed → retrieve → generate*. Real systems hit three practical walls immediately:

1. **Memory** — `float32` vectors are expensive to keep in RAM at scale.
2. **Latency & cost** — users ask the same question in slightly different words over and over.
3. **Reliability** — vector search always returns *something*, even when the knowledge base doesn't have the answer.

**RAG Engineering Labs** walks through each problem in five standalone, runnable notebooks — building the failure first, then implementing the fix in a few dozen lines of Python, and measuring the result live against real services.

```mermaid
flowchart LR
    subgraph S1["Storage"]
        N1["01 Vector Quantization<br/>NumPy + Qdrant"]
    end
    subgraph S2["Caching"]
        N2["02 Semantic Cache<br/>Redis + RedisVL"]
    end
    subgraph S3["Control Flow (LangGraph)"]
        N3["03 Self-RAG<br/>Reflect on answers"]
        N4["04 Corrective RAG<br/>Grade retrieval + Tavily"]
        N5["05 Adaptive RAG<br/>Route questions at START"]
    end
    S1 --> S2 --> S3
```

---

## Labs

| # | Notebook | Focus | Stack |
| :-: | --- | --- | --- |
| **01** | [`01_vector_quantization_beginner.ipynb`](./01_vector_quantization_beginner.ipynb) | Scalar (SQ), Product (PQ), and Binary (BQ) quantization from scratch and in Qdrant — measuring **Recall@10** vs **server RAM** | `numpy`, `qdrant-client` |
| **02** | [`02_semantic_cache_beginner.ipynb`](./02_semantic_cache_beginner.ipynb) | Exact hashing cache vs semantic cache-aside, cosine thresholds, false hits, and TTL expiration | `redis`, `redisvl`, `HFTextVectorizer`, MeshAPI / OpenAI |
| **03** | [`03_self_rag_beginner.ipynb`](./03_self_rag_beginner.ipynb) | Generate a draft, critique grounding against retrieved notes, and abstain instead of guessing | `langgraph`, `langchain-openai`, `numpy` |
| **04** | [`04_corrective_rag_beginner.ipynb`](./04_corrective_rag_beginner.ipynb) | Grade retrieved context before answering; fall back to live web search when local notes fall short | `langgraph`, `langchain-openai`, `tavily-python` |
| **05** | [`05_adaptive_rag_beginner.ipynb`](./05_adaptive_rag_beginner.ipynb) | Classify each query at `START` and route to direct chat, RAG retrieval, or a polite decline | `langgraph`, `langchain-openai`, `numpy` |

> **Recommended path:** work through `01` → `05` in order. Labs `01–02` build intuition for cost and retrieval; `03–05` build decision-making graphs on top.

### Sample Measured Snapshot (Lab 01 — Qdrant)

From the committed run on 20,000 synthetic 128-dim `float32` vectors:

| Collection | Codes / Vector | Reported Server RAM | Recall@10 |
| --- | ---: | ---: | ---: |
| `fp32_exact` | 0 B | 0.694 MiB | `0.900` |
| `fp32_sq` (INT8) | 128 B | 3.212 MiB | `0.889` |
| `fp32_pq` (×16) | 32 B | 1.699 MiB | `0.531` |
| `fp32_bq` (1-bit) | 16 B | 0.999 MiB | `0.196` |

*(Numbers will vary slightly across environments and runs.)*

---

## Quickstart

### Prerequisites

- **Python 3.10+**
- **[`uv`](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **Docker** (for Labs `01` and `02`)
- **API key**: either a **MeshAPI** key (OpenAI-compatible) or an **OpenAI** key (for Labs `02–05`)
- **Tavily API key** (free tier at [tavily.com](https://www.tavily.com/), for Lab `04`)

### 1. Clone & Install

```bash
git clone https://github.com/Murtuzasaifee/rag-engineering-labs.git
cd rag-engineering-labs

# Recommended (uses pyproject.toml + uv.lock)
uv sync --all-groups
```

<details>
<summary>Using pip instead of uv?</summary>

```bash
pip install -r requirements.txt
```

</details>

### 2. Configure Environment

```bash
cp .env.example .env
```

Notebooks `02–05` support **MeshAPI** (preferred when set) and automatically fall back to standard **OpenAI**:

**Option A — MeshAPI (OpenAI-compatible endpoint)**

```env
MESH_API_KEY=rsk_your_mesh_api_key
OPENAI_BASE_URL=https://api.meshapi.ai/v1
MODEL=openai/gpt-4.1-mini
# Optional override (defaults to openai/text-embedding-3-small on MeshAPI)
# EMBEDDING_MODEL=openai/text-embedding-3-small

# Required for Lab 04 (Corrective RAG)
TAVILY_API_KEY=tvly_your_tavily_key
```

**Option B — OpenAI directly**

```env
OPENAI_API_KEY=sk-your-openai-key
# Optional overrides
# MODEL=gpt-4o-mini
# EMBEDDING_MODEL=text-embedding-3-small

# Required for Lab 04 (Corrective RAG)
TAVILY_API_KEY=tvly_your_tavily_key
```

> `.env` is gitignored — never commit API keys.

### 3. Start Local Services (Labs 01 & 02)

```bash
docker compose up -d
```

| Service | Image | Local Endpoint | Used By |
| --- | --- | --- | --- |
| Qdrant | `qdrant/qdrant:v1.20.4` | `http://localhost:6335` | Lab 01 |
| Redis | `redis:8.4.10` | `localhost:16380` | Lab 02 |

Non-default host ports are used to avoid conflicts with any existing local Qdrant (`6333`) or Redis (`6379`) instances. Stop both anytime with:

```bash
docker compose down
```

### 4. Launch Jupyter

```bash
uv run jupyter lab
# or: uv run jupyter notebook
```

Open any notebook and run all cells top to bottom.

---

## Project Layout

```text
rag-engineering-labs/
├── 01_vector_quantization_beginner.ipynb   # SQ / PQ / BQ by hand + Qdrant
├── 02_semantic_cache_beginner.ipynb        # Exact vs semantic cache in RedisVL
├── 03_self_rag_beginner.ipynb              # Self-RAG reflection graph (LangGraph)
├── 04_corrective_rag_beginner.ipynb        # CRAG retrieval grader + Tavily fallback
├── 05_adaptive_rag_beginner.ipynb          # Query routing graph (LangGraph)
├── docker-compose.yml                      # Qdrant (:6335) & Redis (:16380)
├── pyproject.toml                          # Project metadata & dependencies
├── requirements.txt                        # Pip-compatible dependency list
├── uv.lock                                 # Locked dependency graph
└── .env.example                            # Environment variable template
```

---

## Good to Know

- **Live outputs vs saved outputs**: notebooks include saved sample outputs from real runs; live LLM phrasing and timings will vary slightly when you re-run them.
- **No external DB for Labs 03–05**: documents are embedded in memory with NumPy cosine similarity, so you only need an LLM/embedding API key (plus Tavily for Lab `04`).
- **First run of Lab 02**: `redis/langcache-embed-v2` downloads once via `HFTextVectorizer` and is cached locally afterwards.
- **Cleanup**: Labs `01` and `02` include cleanup cells to remove test collections and cache entries when you're done.

---

<div align="center">

Maintained by **Murtuza Saifee** · [GitHub](https://github.com/Murtuzasaifee)

</div>
