import json
import os
from typing import Any

from neo4j import GraphDatabase
from openai import OpenAI

from src.md_utils import parse_markdown_doc


def _neo4j_database() -> str:
    db = os.getenv("NEO4J_DATABASE", "neo4j").strip()
    return db or "neo4j"


def _neo4j_driver():
    uri = os.environ["NEO4J_URI"].strip()
    user = (os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER") or "").strip()
    password = os.environ["NEO4J_PASSWORD"].strip()

    if not user:
        raise ValueError("Missing Neo4j username: set NEO4J_USERNAME (or NEO4J_USER) in .env.")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    return driver


def _extract_triples(text: str, source_url: str) -> list[dict[str, str]]:
    api_key = os.environ["OPENAI_API_KEY"].strip()
    model = os.getenv("CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

    client = OpenAI(api_key=api_key)
    prompt = (
        "Extract factual triples from the text as JSON: "
        '{"triples": [{"subject": "...", "relation": "...", "object": "..."}]}. '
        "Keep relation names concise UPPER_SNAKE_CASE. Only include explicit facts.\n\n"
        f"Source: {source_url}\nText:\n{text[:6000]}"
    )

    resp = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )

    raw_content = resp.choices[0].message.content or "{}"
    data = json.loads(raw_content)
    raw_triples = data.get("triples", [])
    if not isinstance(raw_triples, list):
        return []

    cleaned: list[dict[str, str]] = []
    for item in raw_triples:
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject", "")).strip()
        relation = str(item.get("relation", "")).strip().upper().replace(" ", "_")
        obj = str(item.get("object", "")).strip()
        if subject and relation and obj:
            cleaned.append({"subject": subject, "relation": relation, "object": obj})
    return cleaned


def build_krag_index(md_path: str) -> dict[str, Any]:
    meta, body = parse_markdown_doc(md_path)
    source_url = meta.get("source_url", md_path)

    if not body.strip():
        return {"triples_indexed": 0, "source_url": source_url}

    triples = _extract_triples(body, source_url)
    if not triples:
        return {"triples_indexed": 0, "source_url": source_url}

    cypher = """
    UNWIND $triples AS t
    MERGE (s:Entity {name: t.subject})
    MERGE (o:Entity {name: t.object})
    MERGE (s)-[r:RELATES {type: t.relation, source_url: $source_url}]->(o)
    """

    database = _neo4j_database()
    driver = _neo4j_driver()
    try:
        with driver.session(database=database) as session:
            session.execute_write(
                lambda tx: tx.run(cypher, triples=triples, source_url=source_url).consume()
            )
    finally:
        driver.close()

    return {"triples_indexed": len(triples), "source_url": source_url}


def retrieve_krag(query: str, limit: int = 12) -> list[dict[str, Any]]:
    terms = [w.strip(".,?!\"'()[]{}:;").lower() for w in query.split()]
    terms = [t for t in terms if len(t) > 3][:5]
    if not terms:
        return []

    cypher = """
    MATCH (s:Entity)-[r:RELATES]->(o:Entity)
    WHERE any(term IN $terms WHERE
        toLower(s.name) CONTAINS term OR
        toLower(o.name) CONTAINS term OR
        toLower(r.type) CONTAINS term
    )
    RETURN
        s.name AS subject,
        r.type AS relation,
        o.name AS object,
        r.source_url AS source_url
    LIMIT $limit
    """

    database = _neo4j_database()
    driver = _neo4j_driver()
    try:
        with driver.session(database=database) as session:
            records = session.execute_read(
                lambda tx: list(tx.run(cypher, terms=terms, limit=limit))
            )
    finally:
        driver.close()

    return [
        {
            "source": "KRAG",
            "text": f"{rec['subject']} -[{rec['relation']}]-> {rec['object']}",
            "metadata": {"source_url": rec["source_url"]},
        }
        for rec in records
    ]