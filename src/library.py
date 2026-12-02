# ============================================================
# library.py
# Purpose: The "document library" behind the RAG feature.
#   - Stores each uploaded page (image file + OCR text + metadata)
#   - Finds the pages most relevant to a question, three ways:
#       "tfidf"  keyword matching over the page text
#       "dense"  meaning-based search: page text is split into chunks,
#                each chunk becomes a vector (embedding), and the vectors
#                are searched with FAISS
#       "hybrid" both rankings merged with Reciprocal Rank Fusion (RRF)
#
# Storage (inside storage_dir):
#   library.db      SQLite: pages table + chunks table (chunk text and its
#                   embedding vector, stored as bytes)
#   pages/<id>.png  the page images
#
# Embeddings are computed once, stored, and reloaded on restart. Each chunk
# remembers WHICH model made its vector; if the embedding model is changed,
# the old vectors are recomputed instead of being silently mixed in.
# ============================================================

import logging
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import faiss
except ImportError:           # numpy search is used instead (same results, slower)
    faiss = None

log = logging.getLogger("documind")

MODES = ("tfidf", "dense", "hybrid")
CHUNK_WORDS = 120      # words per chunk (about 160-200 tokens, well inside the model limit)
CHUNK_OVERLAP = 30     # words shared between neighbouring chunks
RRF_K = 60             # standard constant for Reciprocal Rank Fusion
EMBED_BATCH = 32


def chunk_text(text, max_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """
    Split page text into overlapping chunks of about max_words words.
    Embedding models read a limited amount of text, and one vector for a whole
    dense page would blur its details; chunks keep each vector specific.
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]
    step = max_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


class DocumentLibrary:

    def __init__(self, storage_dir, embedder=None, mode="hybrid"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.storage_dir = Path(storage_dir)
        self.pages_dir = self.storage_dir / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_dir / "library.db"
        self.requested_mode = mode
        self.embedder = embedder

        # RLock: the web server handles requests in several threads
        self._lock = threading.RLock()

        # keyword index (page level)
        self._ids = []
        self._vectorizer = None
        self._matrix = None

        # dense index (chunk level)
        self._dense_ok = False
        self._index = None          # FAISS index, or None
        self._vectors = None        # numpy fallback when FAISS is not installed
        self._chunk_pages = []      # page_id for every vector row

        self._init_db()
        self.rebuild()

    # ---------- database helpers ----------

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS pages (
                       page_id    TEXT PRIMARY KEY,
                       filename   TEXT NOT NULL,
                       text       TEXT NOT NULL,
                       image_file TEXT,
                       created_at TEXT NOT NULL
                   )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS chunks (
                       chunk_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                       page_id   TEXT NOT NULL,
                       idx       INTEGER NOT NULL,
                       text      TEXT NOT NULL,
                       model     TEXT,
                       embedding BLOB
                   )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_page ON chunks(page_id)")

            # Upgrade path: pages stored by an older version have no chunks yet.
            # (Pages with no text legitimately have none, which costs nothing.)
            legacy = conn.execute(
                "SELECT page_id, text FROM pages "
                "WHERE page_id NOT IN (SELECT DISTINCT page_id FROM chunks)"
            ).fetchall()
            for page_id, text in legacy:
                conn.executemany(
                    "INSERT INTO chunks (page_id, idx, text) VALUES (?, ?, ?)",
                    [(page_id, i, c) for i, c in enumerate(chunk_text(text))],
                )

    # ---------- configuration ----------

    @property
    def mode(self):
        """The retrieval mode actually in use. Falls back to 'tfidf' when
        embeddings are unavailable (no embedder, model failed to load, ...)."""
        if self.requested_mode in ("dense", "hybrid") and self._dense_ok:
            return self.requested_mode
        return "tfidf"

    def attach_embedder(self, embedder):
        with self._lock:
            self.embedder = embedder
            self.rebuild()

    def info(self):
        with closing(self._connect()) as conn:
            n_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return {
            "requested_retriever": self.requested_mode,
            "retriever": self.mode,
            "embedding_model": getattr(self.embedder, "name", None),
            "chunks": n_chunks,
            "vector_search": "faiss" if (self._index is not None) else
                             ("numpy" if self._vectors is not None else None),
        }

    # ---------- adding / removing pages ----------

    def add_page(self, text, filename, image=None, page_id=None, rebuild=True):
        """
        Store one page. `image` is a PIL image (saved as PNG) or None.
        Pass rebuild=False when adding many pages, then call rebuild() once
        (embeddings are then computed in one batch).
        """
        page_id = page_id or uuid.uuid4().hex[:12]
        image_file = None
        if image is not None:
            image_file = f"{page_id}.png"
            image.convert("RGB").save(self.pages_dir / image_file)

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        chunks = chunk_text(text)
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute("DELETE FROM chunks WHERE page_id = ?", (page_id,))
                conn.execute(
                    "INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?, ?)",
                    (page_id, filename, text, image_file, created_at),
                )
                conn.executemany(
                    "INSERT INTO chunks (page_id, idx, text) VALUES (?, ?, ?)",
                    [(page_id, i, c) for i, c in enumerate(chunks)],
                )
            if rebuild:
                self.rebuild()

        return {"page_id": page_id, "filename": filename,
                "chars": len(text), "chunks": len(chunks), "created_at": created_at}

    def delete_page(self, page_id):
        with self._lock:
            with closing(self._connect()) as conn, conn:
                row = conn.execute(
                    "SELECT image_file FROM pages WHERE page_id = ?", (page_id,)
                ).fetchone()
                if row is None:
                    return False
                conn.execute("DELETE FROM pages WHERE page_id = ?", (page_id,))
                conn.execute("DELETE FROM chunks WHERE page_id = ?", (page_id,))
            if row[0]:
                (self.pages_dir / row[0]).unlink(missing_ok=True)
            self.rebuild()
        return True

    # ---------- reading ----------

    def list_pages(self):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT page_id, filename, length(text), created_at "
                "FROM pages ORDER BY created_at, rowid"
            ).fetchall()
        return [{"page_id": r[0], "filename": r[1], "chars": r[2],
                 "created_at": r[3]} for r in rows]

    def get_page(self, page_id):
        for page in self.list_pages():
            if page["page_id"] == page_id:
                return page
        return None

    def image_path(self, page_id):
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT image_file FROM pages WHERE page_id = ?", (page_id,)
            ).fetchone()
        if row is None or not row[0]:
            return None
        path = self.pages_dir / row[0]
        return path if path.exists() else None

    def count(self):
        return len(self._ids)

    # ---------- building the indexes ----------

    def rebuild(self):
        """Rebuild both search indexes from the database."""
        with self._lock:
            self._rebuild_keyword_index()
            self._rebuild_dense_index()

    def _rebuild_keyword_index(self):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT page_id, text FROM pages ORDER BY created_at, rowid"
            ).fetchall()

        self._ids = [r[0] for r in rows]
        self._vectorizer = None
        self._matrix = None
        if not rows:
            return

        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",   # ignore words like "the", "what", "is"
            ngram_range=(1, 2),     # single words and word pairs
            sublinear_tf=True,
        )
        try:
            self._matrix = vectorizer.fit_transform([r[1] for r in rows])
            self._vectorizer = vectorizer
        except ValueError:
            # "empty vocabulary": OCR found no usable words on any page
            self._matrix = None
            self._vectorizer = None

    def _embed_pending_chunks(self):
        """Embed every chunk that has no vector from the CURRENT model yet."""
        name = self.embedder.name
        with closing(self._connect()) as conn:
            pending = conn.execute(
                "SELECT chunk_id, text FROM chunks WHERE embedding IS NULL OR model IS NOT ?",
                (name,),
            ).fetchall()
        for start in range(0, len(pending), EMBED_BATCH):
            batch = pending[start:start + EMBED_BATCH]
            vectors = self.embedder.embed_passages([text for _, text in batch])
            with closing(self._connect()) as conn, conn:
                conn.executemany(
                    "UPDATE chunks SET embedding = ?, model = ? WHERE chunk_id = ?",
                    [(np.asarray(vec, dtype=np.float32).tobytes(), name, cid)
                     for (cid, _), vec in zip(batch, vectors)],
                )

    def _rebuild_dense_index(self):
        self._dense_ok = False
        self._index = None
        self._vectors = None
        self._chunk_pages = []
        if self.embedder is None:
            return
        try:
            self._embed_pending_chunks()
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT page_id, embedding FROM chunks "
                    "WHERE model = ? AND embedding IS NOT NULL ORDER BY chunk_id",
                    (self.embedder.name,),
                ).fetchall()
            if not rows:
                return    # no text in the library yet: nothing to search densely
            vectors = np.ascontiguousarray(
                np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]),
                dtype=np.float32,
            )
            if faiss is not None:
                # Exact (flat) inner-product index. Vectors are normalized, so
                # inner product = cosine similarity. A flat index is the right
                # choice at this scale; approximate indexes (HNSW, IVF) only pay
                # off beyond roughly 100,000 vectors.
                index = faiss.IndexFlatIP(vectors.shape[1])
                index.add(vectors)
                self._index = index
            else:
                self._vectors = vectors
            self._chunk_pages = [r[0] for r in rows]
            self._dense_ok = True
        except Exception as err:      # e.g. model could not be downloaded
            log.warning("Dense retrieval disabled: %s", err)
            self._dense_ok = False
            self._index = None
            self._vectors = None
            self._chunk_pages = []

    # ---------- searching ----------

    def _keyword_rank(self, query):
        """All pages, best first: [(page_id, tfidf_score), ...]."""
        if self._vectorizer is None:
            return [(pid, 0.0) for pid in self._ids]
        query_vec = self._vectorizer.transform([query])
        scores = (self._matrix @ query_vec.T).toarray().ravel().tolist()
        order = sorted(range(len(self._ids)), key=lambda i: (-scores[i], i))
        return [(self._ids[i], scores[i]) for i in order]

    def _dense_rank(self, query, k):
        """Pages ranked by their best-matching chunk: [(page_id, cosine), ...]."""
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        n_search = min(len(self._chunk_pages), max(100, 10 * k))
        if self._index is not None:
            sims, idx = self._index.search(q[None, :], n_search)
            sims, idx = sims[0], idx[0]
        else:
            all_sims = self._vectors @ q
            idx = np.argsort(-all_sims, kind="stable")[:n_search]
            sims = all_sims[idx]
        best = {}
        for sim, i in zip(sims, idx):
            if i < 0:
                continue
            best.setdefault(self._chunk_pages[i], float(sim))   # first hit = highest
        return list(best.items())

    def _hybrid_rank(self, query, k):
        """Reciprocal Rank Fusion: a page's score is the sum of 1/(60 + rank)
        over each ranking it appears in. It combines two rankings without
        having to compare their (incompatible) score scales."""
        keyword = [(p, s) for p, s in self._keyword_rank(query) if s > 0]
        dense = self._dense_rank(query, k)
        fused = {}
        for ranking in (keyword, dense):
            for rank, (pid, _) in enumerate(ranking, start=1):
                fused[pid] = fused.get(pid, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda kv: -kv[1])

    def search(self, query, k=3, method=None):
        """
        Returns up to k pages, best first: [{"page_id", "filename", "score"}].
        method: "tfidf", "dense" or "hybrid" (default: the library's mode).
        Score meaning depends on the method: tfidf and dense give cosine
        similarity; hybrid gives a fused rank score. Compare scores only
        within one method.
        """
        if method is not None and method not in MODES:
            raise ValueError(f"method must be one of {MODES}")
        with self._lock:
            if not self._ids:
                return []
            method = method or self.mode
            if method != "tfidf" and not self._dense_ok:
                method = "tfidf"

            if method == "tfidf":
                ranked = self._keyword_rank(query)
            elif method == "dense":
                ranked = self._dense_rank(query, k)
            else:
                ranked = self._hybrid_rank(query, k)

        names = {p["page_id"]: p["filename"] for p in self.list_pages()}
        return [{"page_id": pid, "filename": names.get(pid, ""),
                 "score": round(float(score), 4)} for pid, score in ranked[:k]]