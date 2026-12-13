# embeddings/embedding_model.py

import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

# Prevent OpenMP runtime library conflict on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

# Suppress HuggingFace verbose downloads and warnings
transformers.logging.set_verbosity_error()


def _resolve_bge_path(model_name: str = "BAAI/bge-base-en-v1.5") -> str:
    """Finds local snapshot path if available to bypass all network checks."""
    hub_cache = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    folder_name = "models--" + model_name.replace("/", "--")
    snap_dir = hub_cache / folder_name / "snapshots"

    if snap_dir.exists():
        snapshots = [d for d in snap_dir.iterdir() if d.is_dir()]
        if snapshots:
            return str(snapshots[0])
    return model_name


class EmbeddingModel:
    """
    Production BGE Embedding Model (BAAI/bge-base-en-v1.5, 768 dimensions).
    Automatically accelerates on NVIDIA CUDA GPUs when available (21x faster),
    with seamless multi-threaded CPU fallback.
    Thread-safe persistent in-process singleton.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        if getattr(self, "_initialized", False):
            return

        with self._lock:
            if getattr(self, "_initialized", False):
                return

            resolved_path = _resolve_bge_path(model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(
                resolved_path,
                local_files_only=os.path.exists(resolved_path),
            )

            # Auto-detect CUDA acceleration
            if torch.cuda.is_available():
                try:
                    self.device = "cuda"
                    self.model = AutoModel.from_pretrained(
                        resolved_path,
                        local_files_only=os.path.exists(resolved_path),
                    ).to(self.device)
                    self.device_name = torch.cuda.get_device_name(0)
                    print(f"[EmbeddingModel] Accelerated via CUDA on {self.device_name}")
                except Exception as cuda_err:
                    print(f"[EmbeddingModel] CUDA init notice: {cuda_err}. Falling back to multi-threaded CPU.")
                    self.device = "cpu"
                    self.device_name = "CPU"
                    cpu_threads = min(os.cpu_count() or 4, 8)
                    torch.set_num_threads(cpu_threads)
                    self.model = AutoModel.from_pretrained(
                        resolved_path,
                        local_files_only=os.path.exists(resolved_path),
                    ).to(self.device)
            else:
                self.device = "cpu"
                self.device_name = "CPU"
                cpu_threads = min(os.cpu_count() or 4, 8)
                torch.set_num_threads(cpu_threads)
                self.model = AutoModel.from_pretrained(
                    resolved_path,
                    local_files_only=os.path.exists(resolved_path),
                ).to(self.device)
                print(f"[EmbeddingModel] Running on CPU with {cpu_threads} threads")

            self.model.eval()

            # Pre-warm model and CUDA kernels
            try:
                with torch.inference_mode():
                    dummy_in = self.tokenizer(["warmup"], return_tensors="pt").to(self.device)
                    self.model(**dummy_in)
            except Exception:
                pass

            self._initialized = True

    def get_device_info(self) -> dict:
        return {
            "device": self.device,
            "device_name": getattr(self, "device_name", self.device),
            "is_cuda": self.device == "cuda",
        }

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: Optional[int] = None,
        progress_callback = None,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        # High-throughput batch sizing: 64 on CUDA, 32 on CPU
        if batch_size is None:
            batch_size = 64 if self.device == "cuda" else 32

        all_embeddings = []
        total_items = len(texts)

        for i in range(0, total_items, batch_size):
            batch_texts = texts[i : i + batch_size]
            encoded_input = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                model_output = self.model(**encoded_input)
                # CLS pooling
                sentence_embeddings = model_output[0][:, 0]
                # L2 normalize
                sentence_embeddings = torch.nn.functional.normalize(
                    sentence_embeddings, p=2, dim=1
                )
                all_embeddings.append(sentence_embeddings.cpu().numpy())

            if progress_callback:
                try:
                    done_count = min(i + batch_size, total_items)
                    progress_callback(done_count, total_items)
                except Exception:
                    pass

        return np.vstack(all_embeddings)