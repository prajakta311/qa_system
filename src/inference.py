# ============================================================
# inference.py
# Purpose: The DocuMind web service.
#   POST   /documents              upload a page -> OCR -> stored in the library
#   GET    /documents              list the library
#   DELETE /documents/{id}         remove a page
#   GET    /documents/{id}/image   the stored page image
#   POST   /ask                    question -> find best page (tfidf / dense / hybrid
#                                  retrieval) -> Qwen2-VL reads it
#   GET    /health                 liveness + model status
#   GET    /                       the web UI (index.html)
#
# Run from the project root:  uvicorn inference:app --app-dir src
# ============================================================

import io
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from embedder import FastEmbedder
from library import DocumentLibrary
from ocr import extract_text

# ---------------- settings (all overridable with environment variables) ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.environ.get("DOCUMIND_STORAGE", PROJECT_ROOT / "storage"))
INDEX_HTML = Path(__file__).resolve().parent / "index.html"

MODEL_ID = os.environ.get("DOCUMIND_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = int(os.environ.get("DOCUMIND_MAX_PIXELS", 512 * 28 * 28))
MAX_NEW_TOKENS = 100
SKIP_MODEL = os.environ.get("DOCUMIND_SKIP_MODEL") == "1"  # used by tests

# Retrieval: "tfidf" (keywords), "dense" (embeddings + FAISS) or "hybrid" (both).
# Default is "tfidf": it scored best in the DocVQA retrieval evaluation (see README).
RETRIEVER = os.environ.get("DOCUMIND_RETRIEVER", "tfidf")
MODEL_CACHE = Path(os.environ.get("DOCUMIND_MODEL_CACHE", STORAGE_DIR / "models"))
SKIP_EMBEDDER = os.environ.get("DOCUMIND_SKIP_EMBEDDER") == "1"  # used by tests

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
TOP_K = 3  # how many candidate pages a search returns

# Starts keyword-only; the embedding model is attached at startup (see lifespan)
library = DocumentLibrary(STORAGE_DIR, mode=RETRIEVER)

_model = None
_processor = None
_model_lock = threading.Lock()  # the model handles one question at a time


# ---------------- the vision-language model ----------------
def load_model():
    """Load Qwen2-VL once. Heavy imports live here so the rest of the app
    (and the tests) start fast."""
    global _model, _processor
    if _model is not None:
        return
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    print("Loading model, please wait...")
    _model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,  # float32 is faster on CPU than float16
        device_map=None,  # no automatic disk offloading
    ).to("cpu")
    _processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    print("Model loaded. Server ready.")


def answer_question(image_path, question):
    """Ask Qwen2-VL one question about one page image."""
    if _model is None:
        raise RuntimeError("The model is not loaded.")
    import torch
    from qwen_vl_utils import process_vision_info

    pil_image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": question},
            ],
        }
    ]

    with _model_lock:
        text_prompt = _processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        inputs = _processor(
            text=[text_prompt],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        ).to(_model.device)

        with torch.inference_mode():
            generated_ids = _model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)

        # Keep only the newly generated tokens (drop the prompt)
        new_ids = generated_ids[:, inputs["input_ids"].shape[1] :]
        answer = _processor.batch_decode(new_ids, skip_special_tokens=True)[0]

    return answer.strip()


def load_embedder():
    """Load the embedding model and switch the library to dense/hybrid search.
    If it cannot be loaded, the service keeps working with keyword search."""
    if RETRIEVER == "tfidf" or SKIP_EMBEDDER:
        return
    try:
        print("Loading embedding model...")
        embedder = FastEmbedder(cache_dir=MODEL_CACHE)
        embedder.warmup()
        library.attach_embedder(embedder)
        print(f"Embedding model ready: {embedder.name} (retriever: {library.mode})")
    except Exception as err:
        print(
            f"WARNING: embedding model unavailable ({err}). Using keyword search only."
        )


@asynccontextmanager
async def lifespan(app):
    load_embedder()
    if not SKIP_MODEL:
        load_model()
    yield


app = FastAPI(title="DocuMind", lifespan=lifespan)


# ---------------- helpers ----------------
def _page_payload(hit):
    return {
        "page_id": hit["page_id"],
        "filename": hit["filename"],
        "score": hit.get("score"),
        "image_url": f"/documents/{hit['page_id']}/image",
    }


# ---------------- routes ----------------
@app.get("/")
def serve_frontend():
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "documents": library.count(),
        **library.info(),
    }


@app.post("/documents")
def upload_document(image: UploadFile = File(...)):
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 20 MB.")
    try:
        page = Image.open(io.BytesIO(data))
        page.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file is not a readable image (use PNG or JPG).")

    text = extract_text(page)
    info = library.add_page(text, image.filename or "page", image=page)
    info["pages_in_library"] = library.count()
    info["text_found"] = bool(text.strip())
    info["retriever"] = library.mode
    return info


@app.get("/documents")
def list_documents():
    return [
        {**p, "image_url": f"/documents/{p['page_id']}/image"}
        for p in library.list_pages()
    ]


@app.get("/documents/{page_id}/image")
def get_document_image(page_id: str):
    path = library.image_path(page_id)
    if path is None:
        raise HTTPException(404, "Page not found.")
    return FileResponse(path)


@app.delete("/documents/{page_id}")
def delete_document(page_id: str):
    if not library.delete_page(page_id):
        raise HTTPException(404, "Page not found.")
    return {"deleted": page_id, "pages_in_library": library.count()}


@app.post("/ask")
def ask(question: str = Form(...), page_id: Optional[str] = Form(None)):
    question = question.strip()
    if not question:
        raise HTTPException(400, "Type a question first.")
    if library.count() == 0:
        raise HTTPException(400, "The library is empty. Add a page first.")

    if page_id:
        # The user chose a specific page: skip the search
        page = library.get_page(page_id)
        if page is None:
            raise HTTPException(404, "Page not found.")
        mode = "selected"
        candidates = [{**page, "score": None}]
    else:
        mode = "retrieved"
        candidates = library.search(question, k=TOP_K)
        best = candidates[0]
        # Keyword-only search with several pages: a score of 0 means no word of
        # the question appears on any page, so say so instead of guessing.
        # (With embeddings every page gets a similarity, so we always answer
        # and show the source page and the alternatives.)
        if library.mode == "tfidf" and library.count() > 1 and best["score"] == 0:
            return {
                "question": question,
                "answer": None,
                "mode": mode,
                "message": "No page seems to match this question. "
                "Rephrase it, or pick the page yourself.",
                "source": None,
                "candidates": [],
            }

    best = candidates[0]
    path = library.image_path(best["page_id"])
    if path is None:
        raise HTTPException(404, "The stored image for this page is missing.")

    try:
        answer = answer_question(path, question)
    except RuntimeError as err:
        raise HTTPException(503, str(err))

    return {
        "question": question,
        "answer": answer,
        "mode": mode,
        "source": _page_payload(best),
        "candidates": [_page_payload(c) for c in candidates],
    }


# Output: {"status":"ok","model_loaded":true,"documents":3,"requested_retriever":"tfidf","retriever":"tfidf","embedding_model":null,"chunks":16,"vector_search":null}
