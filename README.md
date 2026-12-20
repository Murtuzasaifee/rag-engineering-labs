<div align="center">

# 🛰️ RAG Engineering Labs

**Five beginner-friendly Jupyter notebooks that take you inside the machinery of
modern RAG systems** — from how vectors are compressed in a real vector database,
to how LLM-powered caches and self-correcting graphs make retrieval-augmented
generation faster, cheaper, and honest.

`Qdrant` · `RedisVL` · `LangGraph` · `OpenAI` · `Tavily`

</div>

---

## 📌 About

Retrieval-Augmented Generation is more than "embed documents, ask questions".
Production RAG systems have to **fit vectors in RAM**, **avoid paying for the
same LLM call twice**, and **notice when they are about to hallucinate**.

This module teaches those three skills with five self-contained notebooks. Every
notebook is runnable top-to-bottom in a fresh environment — no packages to
import, no test suites, no configuration profiles. Each one shows the failure
first, then builds the fix with a handful of lines of code, then measures the
result **live** against real services.

## 📚 The Notebooks

| # | Notebook | What it teaches | Key measured result |
|---|----------|-----------------|---------------------|
| 01 | 🗜️ `01_vector_quantization_beginner.ipynb` | Scalar / Product / Binary quantization — built by hand in NumPy, then for real in Qdrant | Recall@10 and server RAM for 4 compression schemes |
| 02 | ⚡ `02_semantic_cache_beginner.ipynb` | Exact vs semantic caching with Redis + RedisVL; thresholds, TTL, cache-aside | Hit rate + time saved on real LLM calls |
| 03 | 🪞 `03_self_rag_beginner.ipynb` | Self-RAG: the LLM critiques its own draft and abstains when unsupported | Hallucination caught vs plain RAG |
| 04 | 🔧 `04_corrective_rag_beginner.ipynb` | CRAG: grade retrieved docs, fall back to live **Tavily** web search when they fail | Wrong-source answers corrected at runtime |
| 05 | 🧭 `05_adaptive_rag_beginner.ipynb` | Adaptive RAG: route each question — answer directly, retrieve, or decline | One graph, three question types, zero wasted retrieval |

> 💡 **Suggested order is the numbering.** Notebooks 01–02 build the
> cost-and-retrieval intuition that 03–05 spend.

## 🧠 What you will learn

- 🗜️ **Vector quantization** — why `float32` vectors eat RAM, and how SQ / PQ / BQ
  trade a little recall for 4×–64× less memory (measured, not just described)
- ⚡ **Caching** — exact caches vs semantic caches, what a cosine-similarity
  threshold really controls, and why a loose threshold serves *wrong* answers
- 🪞 **Self-RAG** — LangGraph nodes + reflection: let the model grade its own
  answer before anyone sees it
- 🔧 **CRAG** — grade the *retrieval*, not the answer; fall back to web search
  via `add_conditional_edges`
- 🧭 **Adaptive RAG** — route at `START`: chat / retrieve / decline, so every
  question gets (and only gets) the pipeline it needs

## 🛠️ Prerequisites

| Requirement | Needed for | Notes |
|-------------|-----------|-------|
| 🐍 Python **3.10+** | all notebooks | managed by `uv` |
| 🚀 [`uv`](https://docs.astral.sh/uv/) | all notebooks | package + environment manager |
| 🐳 Docker | notebooks 01, 02 | Qdrant + Redis via `docker compose` |
| 🔑 `OPENAI_API_KEY` | notebooks 02–05 | live LLM + embedding calls |
| 🌐 `TAVILY_API_KEY` | notebook 04 | free tier at [tavily.com](https://www.tavily.com/) |

## ⚙️ Setup

### 1️⃣ Clone the repository

```bash
git clone https://github.com/Murtuzasaifee/rag-engineering-labs.git
cd rag-engineering-labs
```

### 2️⃣ Install dependencies with uv

```bash
# create .venv and install everything (runtime deps + jupyter, from uv.lock)
uv sync --all-groups

# keep the lock file fresh after editing pyproject.toml
uv lock

# add a new dependency later (updates both pyproject.toml and uv.lock)
uv add <package>
```

> No `uv` yet? One line: `curl -LsSf https://astral.sh/uv/install.sh | sh`
>
> Prefer pip? `uv pip install -r requirements.txt` works too.

### 3️⃣ Add your API keys

```bash
cp .env.example .env
# open .env and paste your OPENAI_API_KEY and TAVILY_API_KEY
```

The `.env` file is gitignored — never commit it. 🔒

### 4️⃣ Start the databases (notebooks 01 & 02)

```bash
docker compose up -d        # Qdrant on :6335, Redis on :16380
```

### 5️⃣ Launch Jupyter

```bash
uv run jupyter notebook     # or: uv run jupyter lab
```

Open any notebook and run all cells top to bottom. ▶️

## 🐳 Services

| Service | Image | Host port | Used by |
|---------|-------|-----------|---------|
| Qdrant | `qdrant/qdrant:v1.20.4` | `localhost:6335` | notebook 01 |
| Redis | `redis:8.4.10` | `localhost:16380` | notebook 02 |

Ports are chosen to avoid clashing with a local Qdrant (`6333`) or Redis
(`6379`). Stop everything with `docker compose down`. 🧹

## 📖 Notes

- 📦 The notebooks ship **with executed outputs** as sample results — every
  number was measured live. Your run will be close but not identical; that
  variance is part of the lesson.
- 🤖 All LLM answers are generated live by `gpt-4o-mini` (temperature 0), so
  wording drifts slightly between runs while the *behavior* stays stable.
- 🌐 Notebook 04 calls the real Tavily API — modest usage stays on the free tier.
- 🧲 The embedding model in notebook 02 (`redis/langcache-embed-v2`) downloads
  once and is cached afterwards.

## 🤝 Contributing

Spotted a typo, a unclear explanation, or a cell that could be simpler? Issues
and pull requests are welcome.

---

<div align="center">

<sub>Built for teaching advanced RAG, one small measurable step at a time. 🎓</sub>

**— Murtuza Saifee** · [github.com/Murtuzasaifee](https://github.com/Murtuzasaifee)

</div>
