# ============================================================
# eval_retrieval.py
# Purpose: Measure how well each retriever FINDS the right page.
#
# For every DocVQA question we know which page holds the answer
# (saved by build_corpus.py). We put all pages in a library, search with
# each question using three retrievers, and check where the correct page lands:
#   tfidf   keyword matching
#   dense   embeddings + FAISS (page score = its best-matching chunk)
#   hybrid  both rankings fused with Reciprocal Rank Fusion
#
#   recall@k = share of questions whose correct page is in the top k
#   MRR      = average of 1/rank of the correct page (1.0 is perfect)
#
# Run build_corpus.py first, then:  python src/eval_retrieval.py
# OCR results and embeddings are cached, so re-runs are fast.
# Optional: --embed-model NAME to try another model, --max-pages N for a quick trial.
# ============================================================

import argparse
import json
import time
from pathlib import Path

from embedder import FastEmbedder
from library import DocumentLibrary
from ocr import extract_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = PROJECT_ROOT / "data" / "rag"
PAGES_DIR = RAG_DIR / "pages"
CACHE_FILE = RAG_DIR / "ocr_cache.json"
EVAL_LIBRARY_DIR = RAG_DIR / "eval_library"      # keeps the stored embeddings between runs
MODEL_CACHE = PROJECT_ROOT / "storage" / "models"  # same place the web app uses
RESULTS_FILE = RAG_DIR / "retrieval_results.json"
KS = (1, 3, 5, 10)


def load_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def score_method(library, questions, method):
    """Rank of the correct page for every question, then recall@k and MRR."""
    ranks = []
    for q in questions:
        hits = library.search(q["question"], k=max(KS), method=method)
        found = [h["page_id"] for h in hits]
        ranks.append(found.index(q["page_id"]) + 1 if q["page_id"] in found else None)
    n = len(questions)
    result = {f"recall@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in KS}
    result["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages", type=int, default=None,
                        help="use only the first N pages (quick trial)")
    parser.add_argument("--embed-model", default=None,
                        help="embedding model name (default: BAAI/bge-small-en-v1.5)")
    args = parser.parse_args()

    corpus = load_json(RAG_DIR / "corpus.json", None)
    questions = load_json(RAG_DIR / "questions.json", None)
    if corpus is None or questions is None:
        raise SystemExit("Run `python src/build_corpus.py` first.")

    if args.max_pages:
        corpus = corpus[: args.max_pages]
        keep = {p["page_id"] for p in corpus}
        questions = [q for q in questions if q["page_id"] in keep]

    # ---- 1. OCR every page (cached) ----
    cache = load_json(CACHE_FILE, {})
    start = time.time()
    for i, page in enumerate(corpus, 1):
        if page["page_id"] in cache:
            continue
        cache[page["page_id"]] = extract_text(PAGES_DIR / page["image_file"])
        if i % 10 == 0 or i == len(corpus):
            CACHE_FILE.write_text(json.dumps(cache))
            print(f"OCR {i}/{len(corpus)} pages ({time.time() - start:.0f}s)", flush=True)
    CACHE_FILE.write_text(json.dumps(cache))
    empty = sum(1 for p in corpus if not cache[p["page_id"]].strip())

    # ---- 2. Build the library (stored embeddings are reused) ----
    library = DocumentLibrary(EVAL_LIBRARY_DIR, mode="hybrid")
    existing = {p["page_id"] for p in library.list_pages()}
    wanted = {p["page_id"] for p in corpus}
    for stale in existing - wanted:                  # pages left over from a larger earlier run
        library.delete_page(stale)
    for page in corpus:
        if page["page_id"] not in existing:
            library.add_page(cache[page["page_id"]], page["image_file"],
                             page_id=page["page_id"], rebuild=False)

    print("Embedding pages (first run downloads the model)...", flush=True)
    start = time.time()
    try:
        embedder = FastEmbedder(args.embed_model, cache_dir=MODEL_CACHE)
        embedder.warmup()
        library.attach_embedder(embedder)    # embeds new chunks, builds the FAISS index
    except Exception as err:
        print(f"WARNING: embedding model unavailable ({err}). Only tfidf will be evaluated.")
        library.rebuild()
    print(f"Done in {time.time() - start:.0f}s", flush=True)

    methods = ["tfidf"]
    if library.mode != "tfidf":
        methods += ["dense", "hybrid"]
    info = library.info()

    # ---- 3. Score every method ----
    results = {m: score_method(library, questions, m) for m in methods}

    n_pages, n_q = len(corpus), len(questions)
    chance = {f"recall@{k}": min(k / n_pages, 1.0) for k in KS}

    print()
    print(f"Pages: {n_pages} | Questions: {n_q} | Pages with no OCR text: {empty}")
    print(f"Embedding model: {info['embedding_model']} | chunks: {info['chunks']} | vector search: {info['vector_search']}")
    print()
    print(f"{'':10}" + "".join(f"{m:>9}" for m in methods) + f"{'random':>9}")
    for k in KS:
        key = f"recall@{k}"
        print(f"{key:<10}" + "".join(f"{results[m][key]:>9.1%}" for m in methods) + f"{chance[key]:>9.1%}")
    print(f"{'MRR':<10}" + "".join(f"{results[m]['mrr']:>9.3f}" for m in methods))

    RESULTS_FILE.write_text(json.dumps({
        "pages": n_pages, "questions": n_q, "pages_without_text": empty,
        "embedding_model": info["embedding_model"], "chunks": info["chunks"],
        "methods": results, "random_chance": chance,
    }, indent=2))
    print("\nSaved:", RESULTS_FILE)


if __name__ == "__main__":
    main()