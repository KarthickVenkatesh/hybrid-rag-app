import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.rag_index import retrieve_rag

try:
    from src.krag_index import retrieve_krag  # type: ignore
except ImportError:
    retrieve_krag = None  # type: ignore

try:
    from src.web_search import search_web  # type: ignore
except ImportError:
    search_web = None  # type: ignore


def _normalize_hits(items: Any, source_label: str) -> List[Dict[str, Any]]:
    if not items:
        return []
    normalized: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            meta = dict(item.get("metadata") or {})
            normalized.append(
                {
                    "source": item.get("source") or source_label,
                    "text": item.get("text") or item.get("content") or "",
                    "metadata": meta,
                }
            )
        else:
            normalized.append(
                {
                    "source": source_label,
                    "text": str(item),
                    "metadata": {},
                }
            )
    return normalized


def _run_web_search(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    if callable(search_web):
        try:
            raw = search_web(query, max_results=max_results)
        except TypeError:
            raw = search_web(query)
        return _normalize_hits(raw, "WEB")

    try:
        from ddgs import DDGS  # type: ignore
    except ImportError:
        return []

    results: List[Dict[str, Any]] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "source": "WEB",
                        "text": r.get("body") or r.get("snippet") or "",
                        "metadata": {
                            "source_url": r.get("href") or "",
                            "title": r.get("title") or "",
                        },
                    }
                )
    except Exception:
        return []
    return results


def _run_krag_search(query: str, top_k: int) -> List[Dict[str, Any]]:
    if not callable(retrieve_krag):
        return []
    try:
        raw = retrieve_krag(query, top_k=top_k)
    except TypeError:
        raw = retrieve_krag(query)
    return _normalize_hits(raw, "KRAG")


def _max_rag_score(rag_hits: List[Dict[str, Any]]) -> float:
    scores: List[float] = []
    for hit in rag_hits:
        meta = hit.get("metadata") or {}
        score = meta.get("score")
        if isinstance(score, (int, float)):
            scores.append(float(score))
    return max(scores, default=0.0)


def _format_evidence_block(
    rag_hits: List[Dict[str, Any]],
    krag_hits: List[Dict[str, Any]],
    web_hits: List[Dict[str, Any]],
) -> str:
    sections: List[str] = []

    if rag_hits:
        lines = ["[RAG / FAISS]"]
        for i, h in enumerate(rag_hits, 1):
            meta = h.get("metadata") or {}
            src = meta.get("source_url") or meta.get("title") or "local_index"
            score = meta.get("score")
            score_str = f" (score={score})" if score is not None else ""
            lines.append(f"{i}. ({src}{score_str}) {h.get('text', '')}")
        sections.append("\n".join(lines))

    if krag_hits:
        lines = ["[KRAG / Neo4j AuraDB]"]
        for i, h in enumerate(krag_hits, 1):
            meta = h.get("metadata") or {}
            src = meta.get("source_url") or "aura_graph"
            lines.append(f"{i}. ({src}) {h.get('text', '')}")
        sections.append("\n".join(lines))

    if web_hits:
        lines = ["[WEB / DDGS]"]
        for i, h in enumerate(web_hits, 1):
            meta = h.get("metadata") or {}
            url = meta.get("source_url") or ""
            title = meta.get("title") or "web_result"
            lines.append(f"{i}. {title} — {url}\n   {h.get('text', '')}")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def _synthesize_answer(
    query: str,
    rag_hits: List[Dict[str, Any]],
    krag_hits: List[Dict[str, Any]],
    web_hits: List[Dict[str, Any]],
    web_fallback_used: bool,
) -> str:
    if not (rag_hits or krag_hits or web_hits):
        return (
            "No relevant context was found in the enabled sources (RAG, KRAG, or Web Search), "
            "so I cannot answer that question."
        )

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"].strip())
    model = (
        os.getenv("CHAT_MODEL")
        or os.getenv("OPENAI_CHAT_MODEL")
        or "gpt-4o-mini"
    ).strip()

    evidence_text = _format_evidence_block(rag_hits, krag_hits, web_hits)

    system_prompt = (
        "You are a Hybrid RAG + KRAG assistant. Answer the user's question using ONLY the "
        "retrieved evidence provided below. "
        "When WEB results are present (either explicitly enabled or via fallback), use them "
        "for questions not covered by RAG/KRAG. "
        "Cite sources briefly (e.g., [RAG], [KRAG], or page title/URL for [WEB]). "
        "If the evidence does not contain the answer, state that clearly rather than guessing."
    )

    user_prompt = (
        f"Question: {query}\n"
        f"Automatic web fallback triggered: {web_fallback_used}\n\n"
        f"Retrieved Evidence:\n{evidence_text}"
    )

    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def run_hybrid_query(
    query: str,
    use_rag: bool = True,
    use_krag: bool = True,
    use_web: bool = False,
    top_k: Optional[int] = None,
    auto_web_fallback: bool = True,
    rag_score_threshold: Optional[float] = None,
    web_max_results: int = 5,
    persist_dir: str = "indexes/vector_db",
) -> Dict[str, Any]:
    k = top_k or int(os.getenv("TOP_K", "5"))
    threshold = (
        rag_score_threshold
        if rag_score_threshold is not None
        else float(os.getenv("RAG_WEB_FALLBACK_THRESHOLD", "0.35"))
    )

    # 1. Independent retrieval across enabled toggles
    rag_hits = (
        _normalize_hits(retrieve_rag(query, persist_dir=persist_dir, top_k=k), "RAG")
        if use_rag
        else []
    )
    krag_hits = _run_krag_search(query, top_k=k) if use_krag else []
    web_hits = _run_web_search(query, max_results=web_max_results) if use_web else []

    # 2. Automatic web fallback when local context is empty or below similarity threshold
    web_fallback_used = False
    local_enabled = use_rag or use_krag
    local_empty = (not rag_hits) and (not krag_hits)
    rag_weak = use_rag and (_max_rag_score(rag_hits) < threshold)

    if auto_web_fallback and not use_web and local_enabled and (local_empty or rag_weak):
        fallback_hits = _run_web_search(query, max_results=web_max_results)
        if fallback_hits:
            web_hits = fallback_hits
            web_fallback_used = True

    # 3. Accurate mode badge (distinguishes explicit WEB from WEB_FALLBACK)
    active_modes: List[str] = []
    if use_rag:
        active_modes.append("RAG")
    if use_krag:
        active_modes.append("KRAG")
    if use_web:
        active_modes.append("WEB")
    elif web_fallback_used:
        active_modes.append("WEB_FALLBACK")
    mode_label = "+".join(active_modes) if active_modes else "NONE"

    answer = _synthesize_answer(
        query=query,
        rag_hits=rag_hits,
        krag_hits=krag_hits,
        web_hits=web_hits,
        web_fallback_used=web_fallback_used,
    )

    evidence = {
        "rag": rag_hits,
        "krag": krag_hits,
        "web": web_hits,
    }

    return {
        "mode": mode_label,
        "answer": answer,
        "evidence": evidence,
        "rag": rag_hits,
        "krag": krag_hits,
        "web": web_hits,
        "web_fallback_used": web_fallback_used,
    }


orchestrate = run_hybrid_query