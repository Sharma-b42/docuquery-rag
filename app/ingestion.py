import os
import hashlib
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "data/chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "docuquery_chunks")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-004")


def get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Set it in your .env file.")
    return genai.Client(api_key=api_key)


def get_collection() -> chromadb.Collection:
    Path(CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    client = get_genai_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
    )
    return [emb.values for emb in response.embeddings]


def ingest_pdf(file_path: str, original_filename: str) -> dict:
    reader = PdfReader(file_path)
    collection = get_collection()

    doc_hash = hashlib.md5(original_filename.encode()).hexdigest()[:8]
    ids, documents, metadatas = [], [], []

    for page_index, page in enumerate(reader.pages):
        page_num = page_index + 1
        page_text = page.extract_text() or ""
        chunks = chunk_text(page_text)

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = f"{doc_hash}_p{page_num}_c{chunk_index}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append(
                {
                    "source": original_filename,
                    "page": page_num,
                    "chunk_index": chunk_index,
                }
            )

    if not documents:
        return {
            "filename": original_filename,
            "pages": len(reader.pages),
            "chunks_indexed": 0,
        }

    embeddings = embed_texts(documents)
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "filename": original_filename,
        "pages": len(reader.pages),
        "chunks_indexed": len(documents),
    }
