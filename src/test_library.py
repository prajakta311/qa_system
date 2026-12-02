# Tests for the retrieval layer. They use a small fake embedder (a synonym
# table), so they run offline and fast and need no model download.
# Run from the project root:  pytest tests -q

import re
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import embedder as embedder_module   # noqa: E402
import library as library_module     # noqa: E402
from library import DocumentLibrary, chunk_text   # noqa: E402

# Words that "mean" the same thing share one concept token
CONCEPTS = {
    "cost": "money", "price": "money", "fee": "money", "amount": "money", "total": "money",
    "cancel": "end", "terminate": "end", "termination": "end", "quit": "end",
    "boss": "leader", "manager": "leader", "supervisor": "leader",
}


class FakeEmbedder:
    """Deterministic stand-in for a real embedding model."""

    STOP = {"how", "much", "is", "the", "to", "what", "who", "a", "of", "and", "can", "i", "do", "does"}

    def __init__(self, name="fake-v1", dim=256):
        self.name, self.dim = name, dim
        self.passage_calls = 0     # how many passages were embedded (to test caching)

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in self.STOP:
                continue
            token = CONCEPTS.get(word, word)
            v[zlib.crc32(token.encode()) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts):
        texts = list(texts)
        self.passage_calls += len(texts)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


PAGES = {
    "invoice": "Invoice 1043 Acme Corp. Total amount due 1240.00 dollars. Payment terms net 30 days.",
    "report": "Quarterly report. Europe revenue grew twelve percent. Prepared by the department manager Dr Smith.",
    "contract": "Service agreement. Termination requires ninety days notice. Governing law Oregon.",
    "menu": "Harbor Cafe menu. Espresso 3.50 cappuccino 4.25 blueberry muffin 2.75.",
}


def make_library(tmp_path, embedder="fake", mode="hybrid"):
    emb = FakeEmbedder() if embedder == "fake" else embedder
    lib = DocumentLibrary(tmp_path, embedder=emb, mode=mode)
    ids = {}
    for name, text in PAGES.items():
        ids[name] = lib.add_page(text, f"{name}.png", page_id=name)["page_id"]
    return lib, emb, ids


# ---------- chunking ----------

def test_chunking_short_text_is_one_chunk():
    assert chunk_text("just a few words") == ["just a few words"]
    assert chunk_text("   ") == []


def test_chunking_long_text_overlaps_and_covers_everything():
    words = [f"w{i}" for i in range(300)]
    chunks = chunk_text(" ".join(words), max_words=120, overlap=30)
    assert all(len(c.split()) <= 120 for c in chunks)
    assert len(chunks) == 3
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]          # neighbours overlap
    assert set(" ".join(chunks).split()) == set(words)                # nothing lost


# ---------- retrieval ----------

def test_all_three_methods_find_a_keyword_question(tmp_path):
    lib, _, ids = make_library(tmp_path)
    for method in ("tfidf", "dense", "hybrid"):
        assert lib.search("What is the governing law?", k=1, method=method)[0]["page_id"] == ids["contract"]


def test_dense_and_hybrid_find_paraphrases_that_tfidf_misses(tmp_path):
    lib, _, ids = make_library(tmp_path)
    question = "How can I quit?"                         # shares no words with the contract page
    tfidf = lib.search(question, k=4, method="tfidf")
    assert all(hit["score"] == 0 for hit in tfidf)       # keyword search finds nothing
    assert lib.search(question, k=1, method="dense")[0]["page_id"] == ids["contract"]
    assert lib.search(question, k=2, method="hybrid")[0]["page_id"] == ids["contract"]


def test_hybrid_beats_dense_when_an_exact_keyword_matters(tmp_path):
    lib, _, ids = make_library(tmp_path)
    # "price" is close in meaning to "amount", so dense alone ranks the invoice first.
    # The exact word "espresso" is only on the menu page, and hybrid uses it.
    assert lib.search("espresso price", k=1, method="dense")[0]["page_id"] == ids["invoice"]
    assert lib.search("espresso price", k=1, method="hybrid")[0]["page_id"] == ids["menu"]


def test_hybrid_is_the_default_mode(tmp_path):
    lib, _, _ = make_library(tmp_path)
    assert lib.mode == "hybrid"
    assert lib.info()["vector_search"] in ("faiss", "numpy")


def test_answer_in_a_late_chunk_of_a_long_page_is_found(tmp_path):
    lib = DocumentLibrary(tmp_path, embedder=FakeEmbedder())
    for name in ("invoice", "contract", "menu"):               # no page here mentions a leader
        lib.add_page(PAGES[name], f"{name}.png", page_id=name)
    filler = " ".join(f"filler{i}" for i in range(260))
    lib.add_page(filler + " the supervisor is Dr Novak", "long.png", page_id="long")
    assert lib.info()["chunks"] > 4                            # the long page was split into chunks
    assert lib.search("Who is the boss?", k=1, method="dense")[0]["page_id"] == "long"


# ---------- persistence and caching ----------

def test_embeddings_survive_restart_without_recomputing(tmp_path):
    make_library(tmp_path)
    second = FakeEmbedder()
    lib2 = DocumentLibrary(tmp_path, embedder=second)
    assert second.passage_calls == 0                           # loaded from the database
    assert lib2.mode == "hybrid"
    assert lib2.search("espresso", k=1, method="dense")[0]["page_id"] == "menu"


def test_changing_the_embedding_model_recomputes_vectors(tmp_path):
    make_library(tmp_path)
    other = FakeEmbedder(name="fake-v2")
    DocumentLibrary(tmp_path, embedder=other)
    assert other.passage_calls == len(PAGES)                   # old vectors were not reused


def test_bulk_add_embeds_in_one_rebuild(tmp_path):
    emb = FakeEmbedder()
    lib = DocumentLibrary(tmp_path, embedder=emb)
    for name, text in PAGES.items():
        lib.add_page(text, f"{name}.png", page_id=name, rebuild=False)
    assert emb.passage_calls == 0
    lib.rebuild()
    assert emb.passage_calls == len(PAGES) and lib.mode == "hybrid"


def test_delete_removes_page_chunks_and_vectors(tmp_path):
    lib, _, ids = make_library(tmp_path)
    assert lib.delete_page(ids["menu"]) and not lib.delete_page(ids["menu"])
    assert lib.count() == 3 and lib.info()["chunks"] == 3
    assert all(h["page_id"] != ids["menu"] for h in lib.search("espresso", k=10, method="dense"))


def test_pages_stored_by_an_older_version_are_chunked_and_embedded(tmp_path):
    import sqlite3
    # a database in the OLD format: a pages table and nothing else
    conn = sqlite3.connect(tmp_path / "library.db")
    conn.execute("CREATE TABLE pages (page_id TEXT PRIMARY KEY, filename TEXT NOT NULL, "
                 "text TEXT NOT NULL, image_file TEXT, created_at TEXT NOT NULL)")
    for name, text in PAGES.items():
        conn.execute("INSERT INTO pages VALUES (?, ?, ?, NULL, '2026-01-01T00:00:00+00:00')",
                     (name, f"{name}.png", text))
    conn.commit(); conn.close()

    emb = FakeEmbedder()
    lib = DocumentLibrary(tmp_path, embedder=emb)
    assert lib.mode == "hybrid" and lib.info()["chunks"] == len(PAGES)
    assert emb.passage_calls == len(PAGES)
    assert lib.search("How can I quit?", k=1, method="dense")[0]["page_id"] == "contract"


# ---------- graceful degradation ----------

def test_without_an_embedder_the_library_uses_tfidf(tmp_path):
    lib, _, ids = make_library(tmp_path, embedder=None)
    assert lib.mode == "tfidf"
    assert lib.search("governing law", k=1, method="hybrid")[0]["page_id"] == ids["contract"]   # falls back


def test_embedder_failure_falls_back_to_tfidf(tmp_path):
    class Broken(FakeEmbedder):
        def embed_passages(self, texts):
            raise RuntimeError("model download failed")
    lib, _, ids = make_library(tmp_path, embedder=Broken())
    assert lib.mode == "tfidf"
    assert lib.search("governing law", k=1)[0]["page_id"] == ids["contract"]


def test_numpy_fallback_matches_faiss(tmp_path, monkeypatch):
    lib, _, _ = make_library(tmp_path)
    with_faiss = lib.search("How can I quit?", k=4, method="dense")
    monkeypatch.setattr(library_module, "faiss", None)
    lib.rebuild()
    assert lib.info()["vector_search"] == "numpy"
    without = lib.search("How can I quit?", k=4, method="dense")
    # same best page, and the same score for every page (pages tied at zero may come in any order)
    assert with_faiss[0]["page_id"] == without[0]["page_id"]
    a = {h["page_id"]: h["score"] for h in with_faiss}
    b = {h["page_id"]: h["score"] for h in without}
    assert a.keys() == b.keys()
    assert [a[k] for k in sorted(a)] == pytest.approx([b[k] for k in sorted(a)], abs=1e-3)


def test_blank_pages_only(tmp_path):
    lib = DocumentLibrary(tmp_path, embedder=FakeEmbedder())
    lib.add_page("", "blank.png", page_id="blank")
    assert lib.mode == "tfidf"                                  # nothing to embed
    assert lib.search("anything", k=3)[0]["page_id"] == "blank"


# ---------- the embedder wrapper (fastembed replaced by a stub) ----------

def test_wrapper_adds_prefixes_normalizes_and_sets_cache(tmp_path, monkeypatch):
    seen = {}

    class StubTextEmbedding:
        def __init__(self, model_name, cache_dir=None, **kw):
            seen["init"] = (model_name, cache_dir)

        def embed(self, texts, **kw):
            seen.setdefault("texts", []).extend(texts)
            for _ in texts:
                yield np.array([3.0, 4.0], dtype=np.float32)   # length 5

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=StubTextEmbedding))
    emb = embedder_module.FastEmbedder("BAAI/bge-small-en-v1.5", cache_dir=tmp_path / "models")

    q = emb.embed_query("what is the total")
    p = emb.embed_passages(["page text one", "page text two"])

    assert seen["init"] == ("BAAI/bge-small-en-v1.5", str(tmp_path / "models"))
    assert seen["texts"][0].startswith("Represent this sentence for searching relevant passages: ")
    assert seen["texts"][1:] == ["page text one", "page text two"]          # no passage prefix for bge
    assert np.linalg.norm(q) == pytest.approx(1.0) and p.shape == (2, 2)
    assert np.allclose(p[0], [0.6, 0.8])
    assert (tmp_path / "models").is_dir()


def test_prefix_table():
    assert embedder_module.prefixes_for("nomic-ai/nomic-embed-text-v1.5") == ("search_query: ", "search_document: ")
    assert embedder_module.prefixes_for("intfloat/multilingual-e5-large") == ("query: ", "passage: ")
    assert embedder_module.prefixes_for("sentence-transformers/all-MiniLM-L6-v2") == ("", "")