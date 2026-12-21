# DocuQuery RAG Microservice

A containerized Retrieval-Augmented Generation (RAG) REST API built with FastAPI, ChromaDB, and Google Gemini. Upload PDF documents, index their text into persistent vector storage, and query them with grounded page citations.

## Architecture

```text
PDF Upload (/upload) ──► Chunking (pypdf) ──► Embeddings (gemini-embedding-001) ──► ChromaDB (Persistent Volume)
                                                                                          │
JSON Response w/ Citations ◄── Grounded Answer (gemini-3.5-flash-lite) ◄── Top-K Search (/ask)
```

## Tech Stack
* **API:** FastAPI, Uvicorn, Pydantic (Swagger UI disabled; tested via Postman)
* **RAG & Vector DB:** ChromaDB (persistent local storage), `pypdf`, Google GenAI SDK (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
* **DevOps:** Docker, Docker Compose, Kubernetes (`kind` local cluster, Deployment, Service, PVC, Secrets)

## Project Structure
```text
docuquery-rag/
├── app/
│   ├── __init__.py
│   ├── ingestion.py        # PDF parsing, chunking, embedding, ChromaDB upsert
│   ├── rag_service.py      # Top-K retrieval, citation formatting, grounded generation
│   └── main.py             # FastAPI endpoints (/health, /upload, /ask)
├── eval/
│   └── eval.py             # Automated retrieval & fallback evaluation script
├── k8s/
│   ├── deployment.yaml     # Pod spec with PVC mount, Secret ref & readiness probe
│   ├── pvc.yaml            # 1Gi PersistentVolumeClaim for ChromaDB
│   ├── secret.yaml.example # Secret template (real keys never committed)
│   └── service.yaml        # ClusterIP service on port 8000
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns service status and indexed chunk count |
| `POST` | `/upload` | Accepts `form-data` with key `file` (PDF), chunks, embeds, and indexes it |
| `POST` | `/ask` | Accepts `{"question": "...", "top_k": 4}`, returns grounded answer + page citations |

## Quickstart (Docker Compose)
1. Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   EMBEDDING_MODEL=gemini-embedding-001
   CHROMA_DB_PATH=data/chroma_db
   COLLECTION_NAME=docuquery_chunks
   ```
2. Build and start the container:
   ```powershell
   docker compose up --build -d
   ```
3. Test in Postman using `http://127.0.0.1:8000/health`, `/upload`, and `/ask`.

## Deployment (Local Kubernetes / `kind`)
```powershell
docker compose down

# Import local image into the kind node (Windows PowerShell via cmd /c)
cmd /c "docker save docuquery-rag-docuquery-api:latest | docker exec -i desktop-control-plane ctr --namespace=k8s.io images import -"

# Create secret & apply manifests
kubectl create secret generic docuquery-secrets --from-literal=GEMINI_API_KEY="YOUR_ACTUAL_KEY"
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

# Forward port 8000 to test in Postman
kubectl port-forward svc/docuquery-service 8000:8000
```

## Evaluation
Run the evaluation script against the running API:
```powershell
python eval/eval.py

```
* **Overall Pass Rate:** 4/4 (100.0%)
* **Retrieval Hit Rate:** 2/2
* **Fallback Accuracy:** 2/2
* **Average Latency:** 5.41s
