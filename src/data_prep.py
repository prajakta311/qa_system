from datasets import load_dataset
import os
import json


# Download the raw dataset
def load_raw_data():
    """
    Downloads a small slice of DocVQA (200 examples) from Hugging Face.
    Small slice for now just to build and test our pipeline quickly.
    """
    dataset = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation[:200]")
    return dataset


# Convert ONE example into the format our model needs
def convert_one_example(example):
    """
    Takes one raw example (which has 'question', 'answers', 'image')
    and reshapes it into a "chat" format:
        - a user turn containing the image + question
        - an assistant turn containing the answer

    This is the exact shape Qwen2-VL expects during fine-tuning.
    """

    # DocVQA sometimes gives multiple acceptable answers.
    # We simply take the first one as our training target.
    answer_text = example["answers"][0]

    # Build the user's turn: image + question
    user_turn = {
        "role": "user",
        "content": [
            {"type": "image", "image": example["image"]},
            {"type": "text", "text": example["question"]}
        ]
    }

    # Build the assistant's turn: the answer
    assistant_turn = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": answer_text}
        ]
    }

    # Combine both turns into one training example
    return {"messages": [user_turn, assistant_turn]}


# Save a list of converted examples to disk
def save_dataset_to_disk(examples, split_name):
    """
    Saves the dataset in two parts:
      1. Each image is saved as its own .png file (images can't go inside JSON)
      2. A .jsonl file is written where each line is one example,
         but the image is now referenced by its FILE PATH instead of
         the actual image object.
    """

    # Folder where images will be saved
    images_folder = f"../data/processed/images"
    os.makedirs(images_folder, exist_ok=True)

    # Path of the .jsonl file we're writing (train.jsonl or val.jsonl)
    jsonl_path = f"../data/processed/{split_name}.jsonl"

    # Open the file once, and write one line per example
    with open(jsonl_path, "w") as output_file:

        for index, example in enumerate(examples):

            # ---- Save the image as a real file ----
            image_object = example["messages"][0]["content"][0]["image"]
            image_filename = f"{split_name}_{index}.png"
            image_full_path = f"{images_folder}/{image_filename}"
            image_object.save(image_full_path)

            # ---- Replace the image object with its file path ----
            # (JSON cannot store a raw image object, only text/numbers)
            example["messages"][0]["content"][0]["image"] = image_full_path

            # ---- Write this example as one line of JSON ----
            output_file.write(json.dumps(example) + "\n")

    print(f"Saved {len(examples)} examples to {jsonl_path}")


# Run all the steps above, in order
if __name__ == "__main__":

    # 1. Load raw data
    raw_data = load_raw_data()
    print("Loaded", len(raw_data), "raw examples")

    # 2. Convert every example to our chat format
    converted_data = []
    for example in raw_data:
        converted = convert_one_example(example)
        converted_data.append(converted)
    print("Converted", len(converted_data), "examples")

    # 3. Split into train (90%) and validation (10%)
    split_point = int(0.9 * len(converted_data))
    train_data = converted_data[:split_point]
    val_data = converted_data[split_point:]
    print("Train:", len(train_data), "| Val:", len(val_data))

    # 4. Save both splits to disk
    save_dataset_to_disk(train_data, "train")
    save_dataset_to_disk(val_data, "val")