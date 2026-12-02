# ============================================================
# embedder.py
# Purpose: Turn text into vectors ("embeddings") so that pages can be
#          found by MEANING, not only by shared words.
#
# Uses fastembed: small embedding models run on ONNX Runtime (the same
# engine RapidOCR uses), so there is no PyTorch involved. The model is
# downloaded once from Hugging Face and cached in a folder we control.
#
# Every vector returned is L2-normalized, so the dot product of two
# vectors equals their cosine similarity.
# ============================================================

import os
import threading
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"   # 384 dimensions, about 70 MB

# Some embedding models were trained with text prefixes that mark a piece of
# text as a "query" or a "passage". Using them matches how the model was
# trained and improves retrieval. fastembed does not add them for us.
# (query_prefix, passage_prefix) by model-name start:
PREFIXES = [
    ("BAAI/bge-", ("Represent this sentence for searching relevant passages: ", "")),
    ("snowflake/snowflake-arctic-embed", ("Represent this sentence for searching relevant passages: ", "")),
    ("nomic-ai/nomic-embed-text", ("search_query: ", "search_document: ")),
    ("intfloat/", ("query: ", "passage: ")),
]


def prefixes_for(model_name):
    for start, pair in PREFIXES:
        if model_name.startswith(start):
            return pair
    return ("", "")


def _normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class FastEmbedder:

    def __init__(self, model_name=None, cache_dir=None):
        self.name = model_name or os.environ.get("DOCUMIND_EMBED_MODEL", DEFAULT_MODEL)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.query_prefix, self.passage_prefix = prefixes_for(self.name)
        self._model = None
        self._lock = threading.Lock()

    def warmup(self):
        """Download (first run only) and load the model."""
        if self._model is None:
            from fastembed import TextEmbedding
            kwargs = {}
            if self.cache_dir is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                kwargs["cache_dir"] = str(self.cache_dir)
            self._model = TextEmbedding(model_name=self.name, **kwargs)

    def embed_passages(self, texts):
        """List of strings -> float32 array of shape (n, dim)."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self.warmup()
        with self._lock:
            vectors = list(self._model.embed([self.passage_prefix + t for t in texts]))
        return _normalize(np.stack(vectors))

    def embed_query(self, text):
        """One string -> float32 vector of shape (dim,)."""
        self.warmup()
        with self._lock:
            vector = next(iter(self._model.embed([self.query_prefix + text])))
        return _normalize(vector)