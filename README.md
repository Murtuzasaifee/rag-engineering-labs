<div align="center">

# RAG Engineering Labs

**Hands-on Jupyter notebooks exploring how production RAG systems compress vectors, cache semantics, catch their own mistakes, defend against attacks, and fuse multi-vector retrieval.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-1.20.4-DC244C?style=flat-square)
![Redis](https://img.shields.io/badge/Redis-8.4.10-DC382D?style=flat-square&logo=redis&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0+-1C3C3C?style=flat-square)
![MeshAPI / OpenAI](https://img.shields.io/badge/LLM-MeshAPI_%7C_OpenAI-10A37F?style=flat-square)
![Presidio](https://img.shields.io/badge/PII-Presidio-0078D4?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![AWS Bedrock](https://img.shields.io/badge/AWS-Bedrock-FF9900?style=flat-square&logo=amazonaws&logoColor=white)

</div>

---

## Overview

Most RAG tutorials stop at *embed → retrieve → generate*. Real systems hit four practical walls immediately:

1. **Memory** — `float32` vectors are expensive to keep in RAM at scale.
2. **Latency & cost** — users ask the same question in slightly different words over and over.
3. **Reliability** — vector search always returns *something*, even when the knowledge base doesn't have the answer.
4. **Safety & retrieval quality** — sensitive PII, prompt injections, and single-vector blind spots break production pipelines.

**RAG Engineering Labs** walks through each problem in nine standalone, runnable notebooks — building the failure first, then implementing the fix in a few dozen lines of Python, and measuring the result live against real services.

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
    subgraph S4["Guardrails & Security"]
        N6["06 Presidio PII<br/>Mask & restore"]
        N7["07 Prompt Guard<br/>Injection defense"]
        N8["08 Bedrock Guardrails<br/>Managed policy"]
    end
    subgraph S5["Multi-Vector Search"]
        N9["09 BGE-M3<br/>Dense + Sparse + ColBERT"]
    end
    S1 --> S2 --> S3 --> S4 --> S5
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
| **06** | [`06_presidio_pii.ipynb`](./06_presidio_pii.ipynb) | Detect and anonymize PII — replace, mask, hash, and reversible encrypt → LLM → decrypt | `presidio-analyzer`, `presidio-anonymizer`, `spacy`, OpenAI |
| **07** | [`07_prompt_guard.ipynb`](./07_prompt_guard.ipynb) | Classify prompts as benign / injection / jailbreak using Meta Prompt Guard v1 & v2 | `transformers`, `torch`, Hugging Face, OpenAI |
| **08** | [`08_bedrock_guardrails.ipynb`](./08_bedrock_guardrails.ipynb) | Content filters, denied topics, PII blocking, and contextual grounding with AWS Bedrock Guardrails | `boto3`, AWS Bedrock (`amazon.nova-micro`) |
| **09** | [`09_bge_m3_multivector.ipynb`](./09_bge_m3_multivector.ipynb) | BGE-M3 dense + sparse + ColBERT multi-vector retrieval in Qdrant with hybrid prefetch and MaxSim rerank | `FlagEmbedding`, `qdrant-client`, `matplotlib`, OpenAI |

> **Recommended path:** work through `01` → `09` in order. Labs `01–02` build intuition for cost and retrieval; `03–05` build decision-making graphs; `06–08` secure the pipeline; `09` upgrades retrieval to multi-vector hybrid search.

### Sample Measured Snapshot (Lab 01 — Qdrant)

From the committed run on 20,000 synthetic 128-dim `float32` vectors:

| Collection | Codes / Vector | Reported Server RAM | Recall@10 |
| --- | ---: | ---: | ---: |
| `fp32_exact` | 0 B | 0.694 MiB | `0.900` |
| `fp32_sq` (INT8) | 128 B | 3.212 MiB | `0.886` |
| `fp32_pq` (×16) | 32 B | 1.830 MiB | `0.554` |
| `fp32_bq` (1-bit) | 16 B | 0.999 MiB | `0.231` |

*(Numbers will vary slightly across environments and runs.)*

---

## Quickstart

### Prerequisites

- **Python 3.10+**
- **[`uv`](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **Docker** (for Labs `01`, `02`, and `09`)
- **API key**: **MeshAPI** (OpenAI-compatible) or **OpenAI** (Labs `02–05` support both; Labs `06`, `07`, and `09` use `OPENAI_API_KEY`)
- **Tavily API key** (free tier at [tavily.com](https://www.tavily.com/), for Lab `04`)
- **Hugging Face token** (`HF_TOKEN`, free — required for Lab `07` after accepting the Llama license on Meta's model pages)
- **AWS credentials** (`bedrock:*` + `InvokeModel` permissions, for Lab `08`)

### 1. Clone & Install

```bash
git clone https://github.com/Murtuzasaifee/rag-engineering-labs.git
cd rag-engineering-labs

# Recommended (uses pyproject.toml + uv.lock; includes security group for Labs 06-08)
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

**Optional — Guardrails & Security Labs (`07–08`)**

```env
# Lab 07 — gated Meta Prompt Guard models on Hugging Face
HF_TOKEN=hf_your_huggingface_token

# Lab 08 — AWS credentials (or use `aws configure`)
AWS_ACCESS_KEY_ID=AKIA_your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_access_key
AWS_DEFAULT_REGION=us-east-1
```

> `.env` is gitignored — never commit API keys.

### 3. Start Local Services (Labs 01, 02 & 09)

```bash
docker compose up -d
```

| Service | Image | Local Endpoint | Used By |
| --- | --- | --- | --- |
| Qdrant | `qdrant/qdrant:v1.20.4` | `http://localhost:6335` | Labs 01, 09 |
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
├── 06_presidio_pii.ipynb                   # Microsoft Presidio PII detection & masking
├── 07_prompt_guard.ipynb                   # Meta Prompt Guard injection defense
├── 08_bedrock_guardrails.ipynb             # AWS Bedrock managed guardrails
├── 09_bge_m3_multivector.ipynb             # BGE-M3 dense + sparse + ColBERT (Qdrant)
├── docker-compose.yml                      # Qdrant (:6335) & Redis (:16380)
├── pyproject.toml                          # Project metadata & dependencies
├── requirements.txt                        # Pip-compatible dependency list
├── uv.lock                                 # Locked dependency graph
└── .env.example                            # Environment variable template
```

---

## Good to Know

- **Live outputs vs saved outputs**: notebooks include saved sample outputs from real runs; live LLM phrasing and timings will vary slightly when you re-run them.
- **No external DB for Labs 03–08**: Labs `03–05` embed documents in memory with NumPy; `06` runs Presidio locally; `07` runs Prompt Guard locally in PyTorch; `08` calls AWS Bedrock.
- **One-time model downloads**:
  - Lab `02`: `redis/langcache-embed-v2` via `HFTextVectorizer`
  - Lab `06`: `en_core_web_lg` spaCy model (~400 MB)
  - Lab `07`: three gated Meta Prompt Guard classifiers (v1 86M, v2 86M, v2 22M)
  - Lab `09`: `BAAI/bge-m3` (~2.3 GB, ungated, runs on CPU)
- **Cleanup**: Labs `01`, `02`, and `08` create collections, cache keys, or real AWS resources — run their cleanup cells when finished (especially Lab `08`).
