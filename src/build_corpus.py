# ============================================================
# build_corpus.py
# Purpose: Build a test corpus for measuring retrieval quality.
#   - Collect the UNIQUE pages from DocVQA (many questions share a page)
#   - Save each page image once
#   - Save every question with the id of the page that answers it
#     (ground truth, used by eval_retrieval.py)
# Output goes to data/rag/ (not committed to git).
# ============================================================

import json
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = PROJECT_ROOT / "data" / "rag"
PAGES_DIR = RAG_DIR / "pages"

# How many DocVQA validation questions to read. More questions = more pages.
NUM_QUESTIONS = 500


def make_page_id(example):
    """A page = document id + page number. Questions on the same page share it."""
    return f"{example['ucsf_document_id']}_{example['ucsf_document_page_no']}"


def main():
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "lmms-lab/DocVQA", "DocVQA", split=f"validation[:{NUM_QUESTIONS}]"
    )

    pages = {}       # page_id -> {"page_id", "image_file"}
    questions = []   # one entry per question, pointing at its page

    for example in dataset:
        page_id = make_page_id(example)

        if page_id not in pages:
            image_file = f"{page_id}.png"
            example["image"].convert("RGB").save(PAGES_DIR / image_file)
            pages[page_id] = {"page_id": page_id, "image_file": image_file}

        questions.append({
            "question_id": example["questionId"],
            "question": example["question"],
            "answers": example["answers"],
            "page_id": page_id,
        })

    (RAG_DIR / "corpus.json").write_text(json.dumps(list(pages.values()), indent=2))
    (RAG_DIR / "questions.json").write_text(json.dumps(questions, indent=2))

    print("Questions:", len(questions))
    print("Unique pages in corpus:", len(pages))
    print("Average questions per page:", round(len(questions) / len(pages), 2))
    print("Saved to:", RAG_DIR)


if __name__ == "__main__":
    main()
    
    