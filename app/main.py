import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.ingestion import get_collection, ingest_pdf
from app.rag_service import answer_question

app = FastAPI(
    title="DocuQuery RAG API",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health_check():
    collection = get_collection()
    return {
        "status": "ok",
        "chunks_indexed": collection.count(),
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp_path = None
    try:
        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        result = ingest_pdf(tmp_path, original_filename=Path(file.filename).name)
        return {"status": "indexed", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/ask")
def ask_documents(payload: AskRequest):
    try:
        return answer_question(payload.question, top_k=payload.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Query failed: {exc}")
