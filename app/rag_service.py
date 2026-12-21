import os
from dotenv import load_dotenv
from google.genai import types

from app.ingestion import get_collection, get_genai_client

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-004")

# Cosine distance threshold (lower = closer match; > 0.65 usually means weak relevance)
MAX_DISTANCE_THRESHOLD = 0.65
FALLBACK_MESSAGE = "Not found in the uploaded documents."


def embed_query(query: str) -> list[float]:
    client = get_genai_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[query],
    )
    return response.embeddings[0].values


def retrieve_chunks(query: str, top_k: int = 4) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []

    query_embedding = embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        if dist <= MAX_DISTANCE_THRESHOLD:
            chunks.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", -1),
                    "distance": round(float(dist), 4),
                }
            )
    return chunks


def answer_question(question: str, top_k: int = 4) -> dict:
    chunks = retrieve_chunks(question, top_k=top_k)

    if not chunks:
        return {
            "question": question,
            "answer": FALLBACK_MESSAGE,
            "found": False,
            "citations": [],
        }

    context_blocks = []
    for i, c in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Chunk {i} | Source: {c['source']} | Page: {c['page']}]\n{c['text']}"
        )
    context_text = "\n\n".join(context_blocks)

    prompt = f"""You are a document Q&A assistant. Answer the user's question using ONLY the context chunks below.
Rules:
- If the answer cannot be found in the context chunks, reply with exactly: {FALLBACK_MESSAGE}
- Cite the exact source filename and page number inline like (source.pdf, p. 2).
- Keep the answer concise and factual.

Context:
{context_text}

Question: {question}
"""

    client = get_genai_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.1),
    )

    answer_text = (response.text or "").strip()
    if not answer_text or FALLBACK_MESSAGE.lower() in answer_text.lower():
        return {
            "question": question,
            "answer": FALLBACK_MESSAGE,
            "found": False,
            "citations": [],
        }

    # Deduplicate citations by (source, page)
    seen = set()
    citations = []
    for c in chunks:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            citations.append(
                {
                    "source": c["source"],
                    "page": c["page"],
                    "distance": c["distance"],
                }
            )

    return {
        "question": question,
        "answer": answer_text,
        "found": True,
        "citations": citations,
    }
