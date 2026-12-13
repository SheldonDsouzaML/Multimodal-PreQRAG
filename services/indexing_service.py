# services/indexing_service.py

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from embeddings.embedding_model import EmbeddingModel
from embeddings.vector_store import VectorStore
from ingestion.docx_loader import DOCXLoader
from ingestion.ocr_processor import OCRProcessor
from ingestion.pdf_loader import PDFLoader
from preprocessing.chunker import DocumentChunker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
FAISS_PATH = VECTORSTORE_DIR / "faiss.index"
METADATA_PATH = VECTORSTORE_DIR / "metadata.pkl"

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".log",
    ".yaml",
    ".yml",
    ".py",
    ".rst",
}


class IndexingService:
    """
    PreQRAG Indexing Service.
    Supports multimodal inputs (PDF, DOCX, Images, Text/CSV/Markdown) and scales to large datasets.
    """

    def __init__(self, embedder: Optional[EmbeddingModel] = None):
        self.chunker = DocumentChunker()
        self._embedder = embedder
        self.ocr_processor = None

    @property
    def embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = EmbeddingModel()
        return self._embedder

    def get_ocr_processor(self):
        if self.ocr_processor is None:
            self.ocr_processor = OCRProcessor()
        return self.ocr_processor

    def load_document(
        self,
        file_path: str,
        original_name: Optional[str] = None
    ) -> Dict[str, Any]:
        extension = os.path.splitext(file_path)[1].lower()
        source_name = original_name or os.path.basename(file_path)

        if extension == ".pdf":
            # Attempt fast digital text extraction first (zero OCR overhead for digital PDFs)
            document = PDFLoader.extract_text(file_path, ocr_processor=None)
            # Only trigger OCR fallback if PDF has zero digital text (scanned document)
            raw_text = document.get("content", "").strip()
            if not raw_text or raw_text.startswith("[Empty PDF document"):
                document = PDFLoader.extract_text(
                    file_path,
                    ocr_processor=self.get_ocr_processor()
                )

        elif extension == ".docx":
            document = DOCXLoader.extract_text(file_path)

        elif extension in IMAGE_EXTENSIONS:
            import shutil
            assets_dir = VECTORSTORE_DIR / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            saved_asset_path = assets_dir / Path(file_path).name
            try:
                shutil.copy2(file_path, saved_asset_path)
                image_asset_str = str(saved_asset_path)
            except Exception:
                image_asset_str = str(file_path)

            text = self.get_ocr_processor().extract_text(file_path)
            document = {
                "content": text,
                "source": source_name,
                "type": "image",
                "image_path": image_asset_str,
                "pages": [{
                    "content": text,
                    "source": source_name,
                    "page": 1,
                    "type": "image",
                    "image_path": image_asset_str,
                }],
            }

        elif extension in TEXT_EXTENSIONS:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            document = {
                "content": text,
                "source": source_name,
                "type": "text",
                "pages": [{
                    "content": text,
                    "source": source_name,
                    "page": 1,
                    "type": "text"
                }],
            }

        else:
            # Flexible fallback for any readable plaintext file
            try:
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
                document = {
                    "content": text,
                    "source": source_name,
                    "type": "text",
                    "pages": [{
                        "content": text,
                        "source": source_name,
                        "page": 1,
                        "type": "text"
                    }],
                }
            except Exception:
                raise ValueError(f"Unsupported file format: {extension}")

        if original_name:
            document["source"] = original_name
            if "pages" in document and isinstance(document["pages"], list):
                for p in document["pages"]:
                    p["source"] = original_name

        if not document.get("content", "").strip():
            raise ValueError(f"No readable content found in {source_name}")

        return document

    def index_documents(
        self,
        file_infos: List[Dict[str, str]],
        replace: bool = False,
        progress_callback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if not file_infos:
            raise ValueError("No files were provided for indexing.")

        if progress_callback:
            progress_callback(10, f"Extracting {len(file_infos)} document(s)...")

        all_new_chunks = []
        uploaded_sources = set()

        for idx, file_info in enumerate(file_infos, 1):
            doc_path = file_info["path"]
            orig_name = file_info.get("original_name") or os.path.basename(doc_path)
            uploaded_sources.add(orig_name)

            document = self.load_document(doc_path, orig_name)
            chunks = self.chunker.chunk_document(document)
            all_new_chunks.extend(chunks)

        all_new_chunks = [
            c for c in all_new_chunks if c.get("content", "").strip()
        ]

        if not all_new_chunks:
            raise ValueError("No text chunks could be generated from the provided files.")

        if progress_callback:
            progress_callback(25, f"Split into {len(all_new_chunks)} semantic passages. Generating embeddings...")

        vector_db = VectorStore()
        has_existing = False
        existing_sources = set()

        # Check existing index for incremental appending
        if not replace and FAISS_PATH.exists() and METADATA_PATH.exists():
            try:
                vector_db.load(FAISS_PATH, METADATA_PATH)
                if vector_db.index is not None and vector_db.metadata:
                    has_existing = True
                    existing_sources = {c.get("source") for c in vector_db.metadata}
            except Exception as e:
                print(f"[IndexingService] Notice loading existing index: {e}")
                has_existing = False

        # Progress tracking helper for embeddings
        def _on_embed_progress(done: int, total: int):
            if progress_callback and total > 0:
                pct = 25 + int((done / total) * 65)  # 25% -> 90%
                accel = getattr(self.embedder, "device_name", "GPU/CPU")
                progress_callback(pct, f"Embedding passages on {accel} ({done}/{total})...")

        # CASE 1: Pure Incremental Append (new documents do not overwrite existing sources)
        if has_existing and not any(s in existing_sources for s in uploaded_sources):
            new_texts = [c["content"] for c in all_new_chunks]
            new_embeddings = self.embedder.encode(new_texts, progress_callback=_on_embed_progress)
            vector_db.add_documents(new_embeddings, all_new_chunks)

        # CASE 2: Partial overwrite of existing files (re-assemble index)
        elif has_existing and any(s in existing_sources for s in uploaded_sources):
            remaining_chunks = [
                c for c in vector_db.metadata
                if c.get("source") not in uploaded_sources
            ]
            combined_chunks = remaining_chunks + all_new_chunks
            combined_texts = [c["content"] for c in combined_chunks]
            embeddings = self.embedder.encode(combined_texts, progress_callback=_on_embed_progress)

            fresh_db = VectorStore()
            fresh_db.add_documents(embeddings, combined_chunks)
            vector_db = fresh_db

        # CASE 3: Fresh brand new index (replace=True or first run)
        else:
            new_texts = [c["content"] for c in all_new_chunks]
            embeddings = self.embedder.encode(new_texts, progress_callback=_on_embed_progress)

            fresh_db = VectorStore()
            fresh_db.add_documents(embeddings, all_new_chunks)
            vector_db = fresh_db

        if progress_callback:
            progress_callback(95, "Finalizing vector store & BM25 index...")

        os.makedirs(VECTORSTORE_DIR, exist_ok=True)
        vector_db.save(FAISS_PATH, METADATA_PATH)

        if progress_callback:
            progress_callback(100, f"Indexed {len(all_new_chunks)} chunks successfully!")

        return {
            "documents": len(file_infos),
            "chunks": len(all_new_chunks),
            "total_chunks": len(vector_db.metadata),
            "status": "success",
        }

    def load_demo_documents(self, progress_callback: Optional[Any] = None) -> Dict[str, Any]:
        """
        Populates the PreQRAG knowledge base with structured demo documents
        covering industrial specs, cloud security, and RAG architecture.
        """
        demo_docs = [
            {
                "path": "demo_specs.txt",
                "original_name": "Equipment_Spec_Centrifugal_Pump_A12.txt",
                "content": """Specification Document: Industrial Equipment & Process Engineering
Document ID: SPEC-IND-2026-A12 | Revision: 4.2 | Classification: Confidential

Section 1: Centrifugal Pump Model A-12 Technical Architecture
The Centrifugal Pump Model A-12 is engineered specifically for continuous chemical process cooling in high-corrosion petrochemical environments.
Specifications & Engineering Tolerances:
- Maximum Continuous Operating Torque: 420 Nm at 3,200 RPM.
- Peak Surge Pressure Capacity: 25.4 bar (tested to 32.0 bar hydrostatically).
- Permissible Fluid Temperature Range: -20°C to +185°C.
- Recommended Lubricant: ISO VG 46 high-viscosity synthetic fluoropolymer lubricant.
- Mandatory Preventative Maintenance & Inspection Interval: Exactly every 500 operating hours.
- Impeller Metallurgy: Duplex Stainless Steel 2205 (ASTM A182 F51) with tungsten carbide face seals.
- Flow Rate: Rated at 145 cubic meters per hour at 85 meters total dynamic head (TDH).
- Fail-Safe Protocol: Vibration exceeding 4.5 mm/s RMS automatically triggers emergency shutdown via SCADA Modbus TCP.""",
            },
            {
                "path": "demo_security.txt",
                "original_name": "Enterprise_Cloud_Security_Compliance_Report.txt",
                "content": """Enterprise Cloud Infrastructure & Security Compliance Report
Document ID: SEC-AZR-2026-V8 | Author: Cloud Security Architecture Team

Section 1: Azure Network Security & Threat Filtering Architecture
The enterprise cloud perimeter utilizes Azure Firewall Premium paired with stateful Layer 3 to Layer 7 deep packet inspection.
Architecture, Key Management, & Cryptographic Security:
- Azure Key Vault Managed HSM provides hardware-isolated FIPS 140-2 Level 3 cryptographic security for automated TLS termination and inspection certificates.
- Payloads are decrypted in ephemeral RAM for IDPS (Intrusion Detection and Prevention System) threat pattern analysis and immediately re-encrypted using TLS 1.3 with AES-256-GCM.
- DDoS Protection: Azure DDoS Network Protection standard enabled with continuous ML traffic telemetry profiling.

Section 2: Regulatory Audits & Compliance Certifications
- PCI DSS 4.0: Level 1 Service Provider validation achieved Q1 2026.
- HIPAA / HITECH: Full cryptographic compliance with zero ePHI unencrypted at rest or in transit.
- SOC 2 Type II: Annual compliance across Security, Availability, and Confidentiality trust principles.
- ISO/IEC 27001:2022 certified enterprise wide.""",
            },
            {
                "path": "demo_preqrag.txt",
                "original_name": "PreQRAG_Research_System_Architecture.txt",
                "content": """PreQRAG: Classifying and Rewriting for Enhanced Retrieval-Augmented Generation
Conference: SIGIR 2025 | Topic: Information Retrieval & Multi-Hop Document Reasoning

Abstract & System Pipeline Overview:
PreQRAG introduces a 5-stage pipeline designed to solve single-hop and complex multi-hop question answering across multimodal corpora.
1. Question Classification (Stage 1):
Classifies incoming questions into single-document or multi-document types using a hybrid LinearSVC classifier (TF-IDF + 24 structural linguistic features) combined with rule-based conjunction and comparison signal extraction.
2. Question Rewriting & Decomposition (Stage 2):
- Single-Document path: Synthesizes dual queries—a sparse-optimized query (keyword-dense for BM25) and a dense-optimized query (semantic core for embeddings).
- Multi-Document path: Decomposes complex compound questions into 2 or more independent, self-contained sub-questions.
3. Hybrid Retrieval (Stage 3):
Joint FAISS IndexFlatIP cosine similarity vector search and BM25 lexical search combined via Reciprocal Rank Fusion (RRF, k=60).
4. Cross-Encoder Reranking (Stage 4):
Joint cross-encoder scoring of question-candidate pairs to prune noisy context and deliver the optimal TOP-3 evidence passages (Paper Table 4).
5. Grounded Generation (Stage 5):
Executes role-based Prompt B with deterministic greedy decoding (temperature=0.0) to eliminate hallucinations and output strict page-level citations.""",
            },
        ]

        import tempfile
        file_infos = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            for item in demo_docs:
                p = Path(tmp_dir) / item["original_name"]
                p.write_text(item["content"], encoding="utf-8")
                file_infos.append({
                    "path": str(p),
                    "original_name": item["original_name"],
                })

            result = self.index_documents(file_infos, replace=True, progress_callback=progress_callback)

        return result

    def clear_index(self) -> None:
        """Clears the FAISS index and metadata store."""
        db = VectorStore()
        os.makedirs(VECTORSTORE_DIR, exist_ok=True)
        db.save(FAISS_PATH, METADATA_PATH)
