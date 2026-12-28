import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
import streamlit as st

from src.krag_index import build_krag_index
from src.orchestrator import run_hybrid_query
from src.rag_index import build_rag_index
from src.scraper import scrape_url_to_markdown

load_dotenv()

DATA_RAW_DIR = Path("data/raw")
VECTOR_DB_DIR = "indexes/vector_db"
DEFAULT_URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs"

st.set_page_config(
    page_title="Hybrid RAG + KRAG Assistant",
    page_icon="🤖",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def _count_raw_files() -> int:
    if not DATA_RAW_DIR.exists():
        return 0
    return len(list(DATA_RAW_DIR.glob("*.md")))


def _render_evidence(evidence: Dict[str, List[Dict[str, Any]]]) -> None:
    rag_items = evidence.get("rag") or []
    krag_items = evidence.get("krag") or []
    web_items = evidence.get("web") or []

    if rag_items:
        st.markdown("**RAG (FAISS)**")
        for idx, item in enumerate(rag_items, 1):
            meta = item.get("metadata") or {}
            score = meta.get("score")
            score_txt = f" — score: `{score}`" if score is not None else ""
            src = meta.get("source_url") or meta.get("title") or "local_index"
            st.caption(f"{idx}. {src}{score_txt}")
            st.write(item.get("text", ""))

    if krag_items:
        st.markdown("**KRAG (Neo4j AuraDB)**")
        for idx, item in enumerate(krag_items, 1):
            meta = item.get("metadata") or {}
            src = meta.get("source_url") or "aura_graph"
            st.caption(f"{idx}. {src}")
            st.write(item.get("text", ""))

    if web_items:
        st.markdown("**WEB (ddgs)**")
        for idx, item in enumerate(web_items, 1):
            meta = item.get("metadata") or {}
            title = meta.get("title") or "web_result"
            url = meta.get("source_url") or ""
            st.caption(f"{idx}. [{title}]({url})" if url else f"{idx}. {title}")
            st.write(item.get("text", ""))

    st.json(evidence)


with st.sidebar:
    st.header("1. Ingest Website")
    target_url = st.text_input("Target URL", value=DEFAULT_URL)

    if st.button("Scrape & Index", type="primary", use_container_width=True):
        if not target_url.strip():
            st.warning("Please enter a valid URL.")
        else:
            status = st.status("Ingestion complete", expanded=True)
            try:
                status.write("Scraping page with BeautifulSoup...")
                md_path = scrape_url_to_markdown(target_url.strip(), output_dir=str(DATA_RAW_DIR))
                status.write(f"Saved Markdown: `{md_path}`")

                status.write("Indexing chunks into FAISS (RAG)...")
                rag_stats = build_rag_index(str(md_path), persist_dir=VECTOR_DB_DIR)
                status.write(f"RAG chunks indexed: {rag_stats.get('chunks_indexed', 0)}")

                status.write("Extracting triples into Neo4j AuraDB (KRAG)...")
                krag_stats = build_krag_index(str(md_path))
                status.write(f"KRAG triples indexed: {krag_stats.get('triples_indexed', 0)}")

                status.update(label="Ingestion complete", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Ingestion failed", state="error", expanded=True)
                st.exception(exc)

    st.caption(f"Indexed source files in `data/raw/`: **{_count_raw_files()}**")

    st.divider()
    st.header("2. Retrieval Sources")
    use_rag = st.toggle("RAG (FAISS)", value=True)
    use_krag = st.toggle("KRAG (Neo4j AuraDB)", value=True)
    use_web = st.toggle("Web Search (ddgs)", value=False)

    auto_web_fallback = st.checkbox(
        "Auto Web Fallback on weak/empty local hits",
        value=True,
    )
    fallback_threshold = st.slider(
        "RAG score fallback threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(os.getenv("RAG_WEB_FALLBACK_THRESHOLD", "0.35")),
        step=0.05,
    )

    active_labels = []
    if use_rag:
        active_labels.append("RAG")
    if use_krag:
        active_labels.append("KRAG")
    if use_web:
        active_labels.append("WEB")
    sidebar_mode = " + ".join(active_labels) if active_labels else "NONE"
    st.info(f"Active mode: **{sidebar_mode}**")

st.title("Hybrid RAG + KRAG Assistant")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("mode"):
            st.caption(f"Mode: `{msg['mode']}`")
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("evidence") is not None:
            with st.expander("View retrieved evidence"):
                _render_evidence(msg["evidence"])

prompt = st.chat_input("Ask a question about indexed schemes or anything else...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and synthesizing..."):
            result = run_hybrid_query(
                query=prompt,
                use_rag=use_rag,
                use_krag=use_krag,
                use_web=use_web,
                auto_web_fallback=auto_web_fallback,
                rag_score_threshold=fallback_threshold,
                persist_dir=VECTOR_DB_DIR,
            )

        mode = result.get("mode", sidebar_mode)
        answer = result.get("answer", "")
        evidence = result.get(
            "evidence",
            {
                "rag": result.get("rag", []),
                "krag": result.get("krag", []),
                "web": result.get("web", []),
            },
        )

        st.caption(f"Mode: `{mode}`")
        st.markdown(answer)
        with st.expander("View retrieved evidence"):
            _render_evidence(evidence)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "mode": mode,
            "content": answer,
            "evidence": evidence,
        }
    )