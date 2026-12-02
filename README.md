# DocuMind: Multi-Document Visual Question Answering

Build a personal library of document pages, then ask questions across all of them. DocuMind finds the most relevant page with hybrid retrieval (keywords plus embeddings), has a vision-language model (Qwen2-VL-2B) read it, and returns the answer together with the page it came from.

> **Demo video:** _add link here_

## What it does

1. **Add pages.** Upload scans or photos of document pages. Each page is stored, OCR reads its text, and the text is indexed.
2. **Ask a question.** The question is matched against every page. The best page goes to Qwen2-VL, which reads the page image and answers.
3. **Check the source.** Every answer shows the page it came from, plus other close matches you can switch to with one click. You can also pick a page yourself.

## Architecture

```
UPLOAD                                         ASK
page image                                     question
   |                                              |
   v                                              v
RapidOCR -> page text                    +--> TF-IDF ranking of pages  --+
   |                                     |                               +--> Reciprocal Rank
   +--> TF-IDF index (whole page)        +--> embed question -> FAISS  --+    Fusion -> top pages
   |                                          search over chunk vectors            |
   +--> split into ~120-word chunks                                                v
        -> embed (bge-small, ONNX)          Qwen2-VL-2B reads the best page image
        -> vectors stored in SQLite              |
           and loaded into FAISS                 v
                                           answer + source page (+ other candidates)
```

- **Three retrievers, one interface** (`library.search(query, method=...)`): `tfidf` (keywords), `dense` (embeddings + FAISS) and `hybrid` (both rankings merged with Reciprocal Rank Fusion). Hybrid is the default.
- **Chunking:** embedding models read a limited window, and one vector per dense page blurs its details. Pages are split into overlapping chunks, and a page's dense score is its best chunk.
- **Embeddings:** `BAAI/bge-small-en-v1.5` via fastembed (ONNX Runtime, no PyTorch), with the query prefix the model was trained with. Vectors are stored in SQLite together with the name of the model that produced them, so changing the model re-embeds instead of mixing vectors.
- **FAISS:** an exact flat inner-product index over normalized vectors (inner product = cosine). A flat index is the right choice at this scale; approximate indexes (HNSW, IVF) pay off beyond roughly 100,000 vectors.
- **Graceful fallback:** if the embedding model cannot be loaded, the service still runs with keyword search, and `/health` reports which retriever is active.
- **Reading:** only the retrieved page goes to the vision-language model, loaded once at startup and used by one request at a time.

## Key engineering decision: evaluate before fine-tuning

The original plan was to fine-tune Qwen2-VL with QLoRA. Before spending GPU budget, I ran a zero-shot baseline of the base model (`evaluate.py`) on held-out DocVQA validation examples.

**Setup:** 20 examples, no fine-tuning, an answer counted correct if the expected string appears in the model output. **Result:** 16/20 (80%) under this strict matching. Some misses are formatting differences (`$ 7,265,516` vs `$7,265,516`), and at least one was a real extraction error. 20 examples is a small sample.

The base model was already strong, so I prioritized retrieval and serving over training. This repository does not contain a trained adapter.

## Retrieval evaluation

`build_corpus.py` collects the unique pages from DocVQA and records which page answers each question. `eval_retrieval.py` indexes those pages and checks where the correct page ranks for every question, for all three retrievers.

| Metric | TF-IDF | Dense (FAISS) | Hybrid | Random |
|---|---|---|---|---|
| Pages / questions | _fill in after running_ | | | |
| recall@1 | _fill in_ | _fill in_ | _fill in_ | |
| recall@3 | _fill in_ | _fill in_ | _fill in_ | |
| recall@5 | _fill in_ | _fill in_ | _fill in_ | |
| MRR | _fill in_ | _fill in_ | _fill in_ | |

DocVQA questions were written with the page in front of the annotator, so many are ambiguous across a whole corpus ("What is the total?"). Treat the numbers as a lower bound for questions written for open search.

## Project structure

```
.
├── src/
│   ├── inference.py        # FastAPI service: /documents, /ask, /health, UI
│   ├── library.py          # page storage (SQLite), chunking, TF-IDF / dense / hybrid search
│   ├── embedder.py         # embedding model wrapper (fastembed, query/passage prefixes)
│   ├── ocr.py              # page image -> text (RapidOCR)
│   ├── index.html          # web UI
│   ├── build_corpus.py     # DocVQA pages + question->page ground truth
│   ├── eval_retrieval.py   # recall@k / MRR for all three retrievers
│   ├── data_prep.py        # DocVQA -> chat-format JSONL (used by evaluate.py)
│   └── evaluate.py         # zero-shot baseline of the base model
├── tests/test_library.py   # retrieval tests (offline, fake embedder)
├── Dockerfile
├── requirements.txt
└── README.md
```

## Run it

### Locally (from the project root)

```bash
pip install -r requirements.txt
uvicorn inference:app --app-dir src
```

Open `http://127.0.0.1:8000/`. The first start downloads the Qwen2-VL weights (about 4.4 GB) and the embedding model (about 70 MB, saved in `storage/models`). Check `http://127.0.0.1:8000/health`: `"retriever": "hybrid"` means embeddings are active.

### With Docker

```bash
docker build -t documind .
docker run -p 8000:8000 -v documind-data:/data -v hf-cache:/root/.cache/huggingface documind
```

The first volume keeps your library and the embedding model between runs, and the second keeps the Qwen2-VL download.

### Tests and retrieval evaluation

```bash
pip install pytest
pytest tests -q
python src/build_corpus.py
python src/eval_retrieval.py
```

### API

| Endpoint | Method | Description |
|---|---|---|
| `/documents` | POST | Upload a page (`image` file). Returns its id, chunk count and whether text was found. |
| `/documents` | GET | List the library. |
| `/documents/{id}` | DELETE | Remove a page. |
| `/documents/{id}/image` | GET | The stored page image. |
| `/ask` | POST | Form fields: `question`, optional `page_id`. Returns the answer, the source page and other candidates. |
| `/health` | GET | Liveness, model status, active retriever, embedding model, number of pages and chunks. |

Settings (environment variables): `DOCUMIND_RETRIEVER` (`tfidf`, `dense` or `hybrid`), `DOCUMIND_EMBED_MODEL`, `DOCUMIND_STORAGE`, `DOCUMIND_MODEL_CACHE`, `DOCUMIND_MAX_PIXELS`.

## Limitations

- **Speed:** on CPU, one answer takes a few minutes. A GPU brings this to seconds.
- **One shared library:** there are no user accounts, so everyone using the same instance shares one library.
- **Images only:** PDFs must be converted to page images first.
- **OCR quality bounds retrieval:** retrieval works on OCR text, so unreadable scans are hard to find (they can still be picked by hand).
- **English embedding model** by default.
- **No authentication, rate limiting or request logging.**
- **Not deployed publicly.** The container is cloud-ready, but no hosted instance is maintained.

## Roadmap

- [ ] Compare other embedding models on the same evaluation (`--embed-model`)
- [ ] Larger zero-shot evaluation with normalized answer matching
- [ ] PDF upload (one page image per PDF page)
- [ ] Per-user libraries
- [ ] Request logging and latency metrics
- [ ] Cloud deployment

## Tech stack

Python, PyTorch, Hugging Face Transformers, Qwen2-VL-2B-Instruct, fastembed (BAAI/bge-small-en-v1.5), FAISS, RapidOCR, scikit-learn, SQLite, FastAPI, Docker, pytest