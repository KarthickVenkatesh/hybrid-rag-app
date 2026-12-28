```markdown
# Hybrid RAG + KRAG Assistant

A modular, Windows-friendly Hybrid RAG + Knowledge Graph RAG (KRAG) application built with Streamlit, OpenAI, **FAISS + BM25 + Reciprocal Rank Fusion (RRF) + Re-ranking**, **Neo4j AuraDB**, and **DuckDuckGo Web Search (`ddgs`)** with automatic fallback.

## Architecture

User queries are executed **independently** across enabled retrieval sources and fused at the orchestration and synthesis layer:

1. **RAG (`src/rag_index.py`) — Hybrid Dense + Sparse + Re-ranking**
   - **Dense Retrieval:** OpenAI embeddings indexed in **FAISS** (`IndexFlatIP`, cosine-normalized).
   - **Sparse Retrieval:** Lexical keyword matching via **`rank-bm25`** (`BM25Okapi`) for exact scheme names, acronyms, and numeric rules (e.g., `SRI`, `RKVY`, `NAIS`, subsidy figures).
   - **Fusion:** **Reciprocal Rank Fusion (RRF)** (`1 / (60 + rank)`) merges dense and sparse candidates into a deduplicated pool.
   - **Re-ranking:** Scores candidates on a calibrated `0.0–1.0` scale using either:
     - `RERANK_BACKEND=openai` *(default — zero extra native binaries, JSON scoring via `gpt-4o-mini`)*
     - `RERANK_BACKEND=flashrank` *(optional local ONNX cross-encoder)*
     - `RERANK_BACKEND=none` *(disables reranking)*
   - Writes the calibrated `rerank_score` into `metadata["score"]` while preserving `dense_score`, `bm25_score`, and `rrf_score` for inspection.

2. **KRAG (`src/krag_index.py`) — Neo4j AuraDB**
   - Extracts clean `(subject, relation, object)` triples from scraped Markdown and indexes them into **Neo4j AuraDB**.
   - Retrieves structured entity relationships alongside source URLs.

3. **Web Search (`src/web_search.py` / `ddgs`)**
   - Runs explicitly when the **Web Search (ddgs)** toggle is enabled.
   - Runs automatically as **`WEB_FALLBACK`** when **Auto Web Fallback** is enabled and either local results are empty or the top RAG `rerank_score` falls below `RAG_WEB_FALLBACK_THRESHOLD` (default `0.35`).

4. **Orchestrator (`src/orchestrator.py`)**
   - Normalizes all hits into `{source, text, metadata}`.
   - Distinguishes explicit `WEB` runs from automatic `WEB_FALLBACK` in the UI mode badge.
   - Synthesizes a single grounded answer citing `[RAG]`, `[KRAG]`, and `[WEB]` sources, and returns an `evidence` dictionary (`rag`, `krag`, `web`) for full auditability.

### Ingestion Pipeline

```mermaid
flowchart LR
    URL["Target URL<br/>(e.g. TNAU Schemes)"] --> SCRAPE["src/scraper.py<br/>BeautifulSoup + Cleanup"]
    SCRAPE --> MD["data/raw/*.md<br/>Frontmatter + Body"]

    MD --> RAG_IDX["src/rag_index.py<br/>Chunking + Embeddings"]
    RAG_IDX --> FAISS["indexes/vector_db/<br/>faiss.index, embeddings.npy,<br/>chunks.json"]

    MD --> KRAG_IDX["src/krag_index.py<br/>Triple Extraction"]
    KRAG_IDX --> NEO4J["Neo4j AuraDB<br/>(Subject, Rel, Object)"]

```

---

## Project Structure

```text
hybrid_rag_app/
├── app.py                   # Streamlit UI (ingest, toggles, fallback slider, evidence viewer)
├── requirements.txt         # Python dependencies
├── .env                     # API keys & configuration (not committed)
├── data/
│   └── raw/                 # Scraped and cleaned Markdown files
├── indexes/
│   └── vector_db/           # Persisted FAISS index, embeddings.npy, chunks.json
└── src/
    ├── scraper.py           # BeautifulSoup scraper -> clean Markdown
    ├── md_utils.py          # Markdown parsing utilities
    ├── rag_index.py         # FAISS + BM25 + RRF + Re-ranking
    ├── krag_index.py        # Neo4j AuraDB triple extraction & retrieval
    ├── web_search.py        # ddgs web search wrapper
    └── orchestrator.py      # Independent retrieval, fallback gating, synthesis

```

---

## Setup & Installation (Windows)

1. **Create and activate a virtual environment** (Python 3.9+):
```cmd
python -m venv venv
venv\Scripts\activate

```


2. **Install dependencies:**
```cmd
pip install -r requirements.txt

```


*(Ensure `rank-bm25` is listed in `requirements.txt`. Optional: install `flashrank` if using `RERANK_BACKEND=flashrank`.)*
3. **Configure `.env`:**
```env
OPENAI_API_KEY=your_openai_api_key
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

# Neo4j AuraDB
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password

# Retrieval & Fallback Tuning
TOP_K=5
RAG_WEB_FALLBACK_THRESHOLD=0.35
RERANK_BACKEND=openai
# RERANK_MODEL=gpt-4o-mini
# FLASHRANK_MODEL=ms-marco-MiniLM-L-12-v2

```



---

## Query, Hybrid Retrieval & Fallback Workflow

```mermaid
flowchart TD
    Q["User Query<br/>(app.py)"] --> ORCH["src/orchestrator.py<br/>run_hybrid_query()"]

    ORCH -->|use_rag=True| DENSE["FAISS IndexFlatIP<br/>dense_score"]
    ORCH -->|use_rag=True| BM25["BM25Okapi<br/>bm25_score"]
    DENSE --> RRF["Reciprocal Rank Fusion<br/>rrf_score"]
    BM25 --> RRF
    RRF --> RERANK["Reranker<br/>(OpenAI / Flashrank)<br/>rerank_score 0.0-1.0"]

    ORCH -->|use_krag=True| KRAG["Neo4j AuraDB<br/>Graph Triples"]

    RERANK --> GATE{"use_web OR<br/>(auto_web_fallback AND<br/>(local_empty OR max_rag < threshold))"}
    KRAG --> GATE

    GATE -->|Yes| WEB["ddgs Web Search<br/>WEB / WEB_FALLBACK"]
    GATE -->|No| SKIP["Skip Web"]

    RERANK --> SYNTH["_format_evidence_block()<br/>& _synthesize_answer()"]
    KRAG --> SYNTH
    WEB --> SYNTH
    SKIP --> SYNTH

    SYNTH --> UI["Streamlit Response<br/>Mode Badge + Answer +<br/>View Retrieved Evidence"]

```

```text
Query ──► orchestrator.py
             ├── RAG:  FAISS + BM25 ──► RRF ──► Rerank (0.0–1.0) ──┐
             ├── KRAG: Neo4j AuraDB triples ───────────────────────┼──► Synthesis + evidence{rag,krag,web}
             └── WEB:  ddgs (toggle OR fallback if weak/empty) ───┘

```

---

## Running the App

```cmd
streamlit run app.py

```

### Using the UI

1. **Ingest Website:** Enter a target URL in the sidebar and click **Scrape & Index** to save cleaned Markdown to `data/raw/`, build the FAISS index in `indexes/vector_db/`, and populate triples in Neo4j AuraDB.
2. **Retrieval Sources:** Toggle **RAG**, **KRAG**, and **Web Search** independently.
3. **Auto Web Fallback:** Keep **Auto Web Fallback on weak/empty local hits** checked and tune the **RAG score fallback threshold** slider (`0.0–1.0`, default `0.35`):
* **Raise (`0.5–0.6`)** to trigger `ddgs` unless local RAG hits are strongly relevant.
* **Lower (`0.15–0.25`)** to prefer local indexed documents unless retrieval clearly misses.


4. **View Retrieved Evidence:** Expand the evidence panel under any response to inspect retrieved chunks, similarity/BM25/RRF/rerank scores, graph triples, web URLs, and raw JSON.

---

## Quick CLI Verification

Verify the local RAG (FAISS + BM25 + RRF + Re-ranking) index build and retrieval:

```cmd
python -c "from dotenv import load_dotenv; load_dotenv(); from src.rag_index import build_rag_index, retrieve_rag; print(build_rag_index('data/raw/agritech_tnau_ac_in_expert_system_paddy_Schemes_html.md')); print([(h['metadata']['score'], h['metadata']['bm25_score'], h['metadata']['dense_score']) for h in retrieve_rag('SRI paddy subsidy eligibility', top_k=3)])"

```

* **In-context query:** Top `score` (`rerank_score`) should sit high (e.g., `0.7–1.0`), keeping `auto_web_fallback` off.
* **Out-of-context query:** `score` should sit low (e.g., `0.0–0.1`), triggering `WEB_FALLBACK`.

```

```