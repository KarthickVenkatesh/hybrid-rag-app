import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

import faiss
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi

from src.md_utils import parse_markdown_doc

FAISS_INDEX_FILE = "faiss.index"
CHUNKS_META_FILE = "chunks.json"
EMBEDDINGS_FILE = "embeddings.npy"


def _get_openai_client() -> OpenAI:
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"].strip())


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0
    length = len(cleaned)
    step = max(chunk_size - chunk_overlap, 1)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start += step

    return chunks


def _embed_texts(texts: List[str], batch_size: int = 64) -> np.ndarray:
    client = _get_openai_client()
    model = (
        os.getenv("EMBEDDING_MODEL")
        or os.getenv("OPENAI_EMBEDDING_MODEL")
        or "text-embedding-3-small"
    ).strip()

    all_vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        all_vectors.extend([item.embedding for item in resp.data])

    vectors = np.asarray(all_vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    faiss.normalize_L2(vectors)
    return vectors


def _load_store(
    persist_dir: str,
) -> Tuple[Optional[faiss.Index], List[Dict[str, Any]], Optional[np.ndarray]]:
    base = Path(persist_dir)
    index_path = base / FAISS_INDEX_FILE
    meta_path = base / CHUNKS_META_FILE
    emb_path = base / EMBEDDINGS_FILE

    if not index_path.exists() or not meta_path.exists():
        return None, [], None

    index = faiss.read_index(str(index_path))
    chunks: List[Dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))
    embeddings = np.load(str(emb_path)) if emb_path.exists() else None
    return index, chunks, embeddings


def build_rag_index(
    md_path: str,
    persist_dir: str = "indexes/vector_db",
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> Dict[str, Any]:
    meta, body = parse_markdown_doc(md_path)
    source_url = (meta.get("source_url") or str(md_path)).strip()
    title = (meta.get("title") or Path(md_path).stem).strip()

    raw_chunks = _chunk_text(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not raw_chunks:
        return {"chunks_indexed": 0, "source_url": source_url}

    new_vectors = _embed_texts(raw_chunks)
    new_records: List[Dict[str, Any]] = [
        {
            "text": chunk,
            "metadata": {
                "source_url": source_url,
                "title": title,
                "file_path": str(md_path),
                "chunk_id": idx,
            },
        }
        for idx, chunk in enumerate(raw_chunks)
    ]

    base = Path(persist_dir)
    base.mkdir(parents=True, exist_ok=True)

    # Preserve chunks from other previously indexed files, replacing stale ones for this source
    _, existing_records, existing_vectors = _load_store(persist_dir)
    kept_records: List[Dict[str, Any]] = []
    kept_indices: List[int] = []

    if (
        existing_records
        and existing_vectors is not None
        and len(existing_records) == existing_vectors.shape[0]
        and existing_vectors.shape[1] == new_vectors.shape[1]
    ):
        for i, rec in enumerate(existing_records):
            rec_url = (rec.get("metadata") or {}).get("source_url")
            if rec_url != source_url:
                kept_records.append(rec)
                kept_indices.append(i)

    if kept_records and existing_vectors is not None:
        all_records = kept_records + new_records
        all_vectors = np.vstack([existing_vectors[kept_indices], new_vectors]).astype(
            np.float32
        )
    else:
        all_records = new_records
        all_vectors = new_vectors.astype(np.float32)

    faiss.normalize_L2(all_vectors)
    index = faiss.IndexFlatIP(all_vectors.shape[1])
    index.add(all_vectors)

    faiss.write_index(index, str(base / FAISS_INDEX_FILE))
    np.save(str(base / EMBEDDINGS_FILE), all_vectors)
    (base / CHUNKS_META_FILE).write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "chunks_indexed": len(new_records),
        "total_chunks": len(all_records),
        "source_url": source_url,
    }


def _rerank_with_openai(
    query: str,
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    client = _get_openai_client()
    model = (
        os.getenv("RERANK_MODEL")
        or os.getenv("CHAT_MODEL")
        or os.getenv("OPENAI_CHAT_MODEL")
        or "gpt-4o-mini"
    ).strip()

    passages = [
        {
            "id": i,
            "text": c["text"][:900],
        }
        for i, c in enumerate(candidates)
    ]

    system_prompt = (
        "You are a search relevance reranker. Given a user query and numbered passages, "
        "score each passage's direct relevance to answering the query on a float scale "
        "from 0.0 (completely irrelevant) to 1.0 (directly answers the query). "
        "Return strict JSON: {\"scores\": [{\"id\": 0, \"score\": 0.0}, ...]} covering every id."
    )
    user_prompt = json.dumps({"query": query, "passages": passages}, ensure_ascii=False)

    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    payload = json.loads(resp.choices[0].message.content or "{}")
    score_map: Dict[int, float] = {}
    for item in payload.get("scores", []):
        try:
            idx = int(item["id"])
            val = max(0.0, min(1.0, float(item["score"])))
            score_map[idx] = val
        except (KeyError, TypeError, ValueError):
            continue

    if not score_map:
        return candidates

    for i, cand in enumerate(candidates):
        rr_score = score_map.get(i, 0.0)
        cand["metadata"]["rerank_score"] = round(rr_score, 4)
        cand["metadata"]["score"] = round(rr_score, 4)

    candidates.sort(
        key=lambda c: (
            c["metadata"].get("rerank_score", 0.0),
            c["metadata"].get("rrf_score", 0.0),
        ),
        reverse=True,
    )
    return candidates


def _rerank_with_flashrank(
    query: str,
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    from flashrank import Ranker, RerankRequest  # type: ignore

    model_name = os.getenv("FLASHRANK_MODEL", "ms-marco-MiniLM-L-12-v2").strip()
    ranker = Ranker(model_name=model_name)
    passages = [{"id": i, "text": c["text"]} for i, c in enumerate(candidates)]
    results = ranker.rerank(RerankRequest(query=query, passages=passages))

    score_map = {int(r["id"]): float(r["score"]) for r in results}
    for i, cand in enumerate(candidates):
        rr_score = max(0.0, min(1.0, score_map.get(i, 0.0)))
        cand["metadata"]["rerank_score"] = round(rr_score, 4)
        cand["metadata"]["score"] = round(rr_score, 4)

    candidates.sort(
        key=lambda c: (
            c["metadata"].get("rerank_score", 0.0),
            c["metadata"].get("rrf_score", 0.0),
        ),
        reverse=True,
    )
    return candidates


def _rerank_candidates(
    query: str,
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    backend = os.getenv("RERANK_BACKEND", "openai").strip().lower()
    if not candidates or backend == "none":
        return candidates

    try:
        if backend == "flashrank":
            return _rerank_with_flashrank(query, candidates)
        return _rerank_with_openai(query, candidates)
    except Exception:
        # Graceful fallback: preserve RRF ranking and dense score if reranker fails
        return candidates


def retrieve_rag(
    query: str,
    persist_dir: str = "indexes/vector_db",
    top_k: int = 5,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    index, records, _ = _load_store(persist_dir)
    if index is None or not records or index.ntotal == 0:
        return []

    total = len(records)
    fetch_k = min(max(top_k * 4, 20), total)

    # 1. Dense retrieval (FAISS)
    q_vec = _embed_texts([query])
    dense_scores_arr, dense_ids_arr = index.search(q_vec, fetch_k)
    dense_rank: Dict[int, int] = {}
    dense_score_map: Dict[int, float] = {}
    for rank, (idx, score) in enumerate(
        zip(dense_ids_arr[0].tolist(), dense_scores_arr[0].tolist()), start=1
    ):
        if 0 <= idx < total:
            dense_rank[idx] = rank
            dense_score_map[idx] = float(score)

    # 2. Sparse lexical retrieval (BM25)
    tokenized_corpus = [_tokenize(r.get("text", "")) for r in records]
    tokenized_query = _tokenize(query)
    bm25_rank: Dict[int, int] = {}
    bm25_score_map: Dict[int, float] = {}

    if tokenized_query and any(tokenized_corpus):
        bm25 = BM25Okapi(tokenized_corpus)
        raw_bm25_scores = bm25.get_scores(tokenized_query)
        sorted_bm25_ids = np.argsort(raw_bm25_scores)[::-1][:fetch_k]
        for rank, idx_np in enumerate(sorted_bm25_ids, start=1):
            idx = int(idx_np)
            score = float(raw_bm25_scores[idx])
            if score > 0.0:
                bm25_rank[idx] = rank
                bm25_score_map[idx] = score

    # 3. Reciprocal Rank Fusion (RRF)
    candidate_ids = set(dense_rank.keys()) | set(bm25_rank.keys())
    fused: List[Tuple[int, float]] = []
    for idx in candidate_ids:
        rrf_score = 0.0
        if idx in dense_rank:
            rrf_score += 1.0 / (rrf_k + dense_rank[idx])
        if idx in bm25_rank:
            rrf_score += 1.0 / (rrf_k + bm25_rank[idx])
        fused.append((idx, rrf_score))

    fused.sort(key=lambda pair: pair[1], reverse=True)
    candidate_limit = min(max(top_k * 3, 15), len(fused))

    candidates: List[Dict[str, Any]] = []
    for idx, rrf_score in fused[:candidate_limit]:
        rec = records[idx]
        meta = dict(rec.get("metadata") or {})
        d_score = round(dense_score_map.get(idx, 0.0), 4)
        b_score = round(bm25_score_map.get(idx, 0.0), 4)
        meta["dense_score"] = d_score
        meta["bm25_score"] = b_score
        meta["rrf_score"] = round(rrf_score, 6)
        meta["score"] = d_score  # overwritten by rerank_score when reranker succeeds
        candidates.append(
            {
                "source": "RAG",
                "text": rec.get("text", ""),
                "metadata": meta,
            }
        )

    # 4. Re-rank candidates and slice to top_k
    reranked = _rerank_candidates(query, candidates)
    return reranked[:top_k]