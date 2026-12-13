# Multimodal PreQRAG

A multimodal document question-answering application based on a pre-question-answering RAG pipeline. It combines query classification and rewriting, hybrid lexical/vector retrieval, evidence reranking, and LLM answer generation with source/page citations.

## Architecture

1. **Ingestion** — PDF (PyMuPDF), DOCX, image/OCR, and text/CSV/Markdown files.
2. **Preprocessing** — sentence-aware chunking with source and page metadata.
3. **Question planning** — rule-based and trained ML classification, dual query rewriting for simple questions, and decomposition for multi-document questions.
4. **Hybrid retrieval** — dense FAISS inner-product search plus BM25 lexical search, fused with Reciprocal Rank Fusion (RRF).
5. **Reranking** — semantic embedding similarity and query-term coverage to select evidence passages.
6. **Generation** — Groq-hosted LLM answers grounded in retrieved context, with document/page references.
7. **Interfaces** — Streamlit UI and FastAPI REST API.

> The current reranker is a bi-encoder similarity/keyword scorer, not a cross-encoder. The OCR path uses EasyOCR only when its model weights are already available locally; otherwise it emits an image descriptor rather than recognized text. Those limitations are important when evaluating image-heavy workloads.

## Requirements

- Python 3.11 recommended.
- A Groq API key for answer generation.
- Optional NVIDIA CUDA-compatible setup for GPU embedding inference. CPU inference is supported.
- OCR model weights are optional; without them, OCR falls back to image metadata.

## Setup

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set your API key:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
CORS_ALLOW_ORIGINS=http://localhost:8501,http://127.0.0.1:8501
```

Do not commit `.env` or paste API keys into source files.

## Run

Start the Streamlit application:

```bash
streamlit run app.py
```

Start the REST API in another terminal:

```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open the API documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

The API supports:
- `GET /` — service status
- `GET /api/v1/health` — health and index status
- `POST /api/v1/query` — ask a question
- `POST /api/v1/upload` — upload supported documents (25 MB maximum per file)
- `GET /api/v1/documents` — list indexed document statistics
- `DELETE /api/v1/documents` — clear the knowledge base

## First use

1. Start the Streamlit app.
2. Click **Load Demo Documents** or upload your own PDF, DOCX, image, or text documents.
3. Ask a question in the Research & Chat page.
4. Expand the evidence drawer and pipeline trace to inspect retrieved passages and query planning.

The first indexing/query operation may download the BAAI/bge-base-en-v1.5 embedding model from Hugging Face if it is not already cached.

## Tests

Run the dependency-light regression suite:

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs these checks on Python 3.11. These checks do not download embedding weights or call the Groq API; run the full app locally to validate those integrations.

## Notes

- The FAISS index and metadata are stored under `vectorstore/`.
- The trained query-complexity model and its evaluation artifacts are under `ml/models/`.
- `vectorstore/metadata.pkl` and model pickle files are Python pickle artifacts. Only load artifacts from sources you trust.
- The GitHub repository may include generated vector index/model artifacts for the demo. Regenerate them through ingestion/training when changing data or embedding models.
