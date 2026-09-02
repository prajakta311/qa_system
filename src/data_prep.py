from datasets import load_dataset

def load_raw_data():
    """
    Loads a small slice of the DocVQA dataset from Hugging Face.
    We start with a small slice (200 examples) purely to inspect
    structure quickly, before committing to loading the full dataset.
    """
    dataset = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation[:200]")
    return dataset


if __name__ == "__main__":
    raw_dataset = load_raw_data()

    # Inspect structure before writing any conversion logic
    print("Number of examples:", len(raw_dataset))
    print("Fields available:", raw_dataset[0].keys())
    print()
    print("Sample question:", raw_dataset[0]["question"])
    print("Sample answers:", raw_dataset[0]["answers"])
    print("Image type:", type(raw_dataset[0]["image"]))