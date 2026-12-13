# server.py
"""
PreQRAG Headless Microservice REST API (SIGIR '25 Architecture).
Deployable on Docker, Kubernetes, Linux, and Windows servers.
Interactive API documentation available at http://localhost:8000/docs
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

# Windows stream and OpenMP configuration
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from llm.groq_client import GroqClient
from services.indexing_service import IndexingService
from services.rag_service import RAGService
from ui.utils import corpus_stats, documents_by_source, load_vector_metadata, clear_vector_metadata_cache

# ============================================================
# FASTAPI APP SETUP
# ============================================================

app = FastAPI(
    title="PreQRAG Multimodal Intelligence API",
    description="Enterprise-grade Document Question Answering using SIGIR '25 PreQRAG Architecture.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {
    ".pdf", ".docx", ".png", ".jpg", ".jpeg", ".webp",
    ".txt", ".md", ".csv", ".json", ".yaml", ".yml",
    ".py", ".log", ".rst",
}

# Global singleton services
rag_service = RAGService()
indexing_service = IndexingService()


# ============================================================
# REQUEST & RESPONSE SCHEMAS
# ============================================================

class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's question or search query", example="What is an inner product?")
    model: Optional[str] = Field(None, description="Groq LLM model to use for generation (defaults to groq/compound-mini)")


class Citation(BaseModel):
    index: int
    source: str
    page: Optional[int] = None
    score: float
    type: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    question_type: str
    is_multi_doc: bool
    citations: List[Citation]
    retrieved_passages: List[Dict[str, Any]]
    query_plan: Dict[str, Any]


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {
        "service": "PreQRAG Multimodal Assistant API",
        "architecture": "SIGIR '25 Pre-Question-Answering for Multi-Document RAG",
        "status": "healthy",
        "docs": "/docs",
    }


@app.get("/api/v1/health")
def health_check():
    metadata = load_vector_metadata()
    stats = corpus_stats(metadata)
    supported_models = GroqClient.get_supported_models()

    return {
        "status": "healthy",
        "index_ready": stats["index_ready"],
        "documents_count": stats["documents"],
        "chunks_count": stats["chunks"],
        "words_count": stats["words"],
        "supported_models": supported_models,
        "default_model": supported_models[0],
    }


@app.post("/api/v1/query", response_model=QueryResponse)
def execute_query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        res = rag_service.ask(req.query, model=req.model)
        plan = res.get("query_plan", {})

        formatted_passages = []
        for item in res.get("retrieved_docs", []):
            doc = item.get("document", item)
            formatted_passages.append({
                "source": doc.get("source", "Unknown"),
                "page": doc.get("page"),
                "score": item.get("score"),
                "content_preview": doc.get("content", "")[:300],
            })

        citations = []
        for c in res.get("citations", []):
            citations.append(Citation(
                index=c.get("index", 1),
                source=c.get("source", "Unknown"),
                page=c.get("page"),
                score=c.get("score", 0.0),
                type=c.get("type", "document"),
            ))

        return QueryResponse(
            query=req.query,
            answer=res.get("answer", ""),
            question_type=plan.get("question_type", "single-document"),
            is_multi_doc=plan.get("is_multi_doc", False),
            citations=citations,
            retrieved_passages=formatted_passages,
            query_plan=plan,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query execution failed: {str(e)}")


@app.post("/api/v1/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        file_infos = []

        for file_number, uploaded in enumerate(files, start=1):
            raw_name = uploaded.filename or "upload.bin"
            original_name = raw_name.replace(chr(92), "/").split("/")[-1]
            if not original_name:
                original_name = "upload.bin"
            extension = Path(original_name).suffix.lower()
            if extension not in ALLOWED_UPLOAD_EXTENSIONS:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported file type: {extension or 'no extension'}",
                )

            # Prefix temporary names to avoid collisions between duplicate uploads.
            dest = tmp_path / f"{file_number}_{original_name}"
            total_bytes = 0
            with dest.open("wb") as output:
                while True:
                    chunk = uploaded.file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"{original_name} exceeds the 25 MB per-file upload limit.",
                        )
                    output.write(chunk)

            file_infos.append({
                "path": str(dest),
                "original_name": original_name,
            })

        try:
            res = indexing_service.index_documents(file_infos, replace=False)
            rag_service.reload_index()
            clear_vector_metadata_cache()

            return {
                "message": f"Successfully indexed {res['documents']} file(s).",
                "indexed_chunks": res["chunks"],
                "total_documents": res["documents"],
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")


@app.get("/api/v1/documents")
def list_documents():
    metadata = load_vector_metadata()
    records = documents_by_source(metadata)
    stats = corpus_stats(metadata)

    return {
        "stats": stats,
        "documents": records,
    }


@app.delete("/api/v1/documents")
def clear_documents():
    try:
        indexing_service.clear_index()
        rag_service.reload_index()
        clear_vector_metadata_cache()
        return {"message": "Knowledge base cleared successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clear failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
