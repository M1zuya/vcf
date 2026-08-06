"""Small, optional local embedding backend for the character knowledge base.

The service remains usable without the model: callers can inspect ``available``
and fall back to lexical retrieval.  Keeping model loading lazy avoids adding
startup latency to social turns that do not need knowledge retrieval.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path


QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class LocalBgeEmbeddings:
    """Lazy BGE encoder using the Transformers already present in production."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        bundled = Path(__file__).resolve().parents[2] / "models" / "bge-small-zh-v1.5"
        configured = str(model_path or os.getenv("RAG_EMBEDDING_MODEL", "")).strip()
        self.model_path = Path(configured).expanduser() if configured else bundled
        self.model_name = self.model_path.name
        self.device = os.getenv("RAG_EMBEDDING_DEVICE", "cpu").strip() or "cpu"
        self.max_length = int(os.getenv("RAG_EMBEDDING_MAX_LENGTH", "384"))
        self.batch_size = max(1, int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", "16")))
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._load_lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self.error = "" if self.model_path.is_dir() else f"model directory not found: {self.model_path}"

    @property
    def available(self) -> bool:
        return self.model_path.is_dir() and not self.error

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.is_dir():
            raise RuntimeError(self.error)
        with self._load_lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                if self.device == "cpu":
                    torch.set_num_threads(max(1, int(os.getenv("RAG_EMBEDDING_CPU_THREADS", "4"))))
                tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
                model = AutoModel.from_pretrained(str(self.model_path), local_files_only=True)
                model.to(self.device)
                model.eval()
                self._torch = torch
                self._tokenizer = tokenizer
                self._model = model
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(self.error) from exc

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        self._load()
        assert self._torch is not None and self._tokenizer is not None and self._model is not None
        prepared = [QUERY_INSTRUCTION + text if query else text for text in texts]
        vectors: list[list[float]] = []
        # Transformers models are thread-safe for inference in practice, but a
        # short lock prevents concurrent first-turn batches from multiplying CPU
        # and memory pressure in ThreadingHTTPServer.
        with self._encode_lock, self._torch.inference_mode():
            for offset in range(0, len(prepared), self.batch_size):
                batch = prepared[offset:offset + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {name: value.to(self.device) for name, value in encoded.items()}
                output = self._model(**encoded).last_hidden_state[:, 0]
                output = self._torch.nn.functional.normalize(output, p=2, dim=1)
                vectors.extend(output.detach().cpu().float().tolist())
        return vectors
