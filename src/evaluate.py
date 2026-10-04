# Testing how well the BASE Qwen2-VL model performs on the validation set.

import json
from PIL import Image
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import gc


# Load the base model 
def load_base_model():
    model_id = "Qwen/Qwen2-VL-2B-Instruct"

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        device_map=None 
    ).to("cpu")

    # Limit image resolution to control memory usage.
    # min_pixels/max_pixels bound how many visual tokens an image
    min_pixels = 256 * 28 * 28
    max_pixels = 1024 * 28 * 28

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels
    )

    return model, processor

# Asking the model ONE question about ONE image
def ask_model(model, processor, image_path, question):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": question}
            ]
        }
    ]

    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    image_inputs, _ = process_vision_info(messages)

    inputs = processor(
        text=[text_prompt],
        images=image_inputs,
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=50)

    trimmed_ids = generated_ids[:, inputs["input_ids"].shape[1]:]

    answer = processor.batch_decode(
        trimmed_ids, skip_special_tokens=True
    )[0]

    # Explicitly deleting large tensors once we're done with them
    del inputs, generated_ids, trimmed_ids

    return answer.strip()


# Load our validation examples from disk
def load_validation_data():
    examples = []

    with open("/content/processed/val.jsonl", "r") as f:
        for line in f:
            item = json.loads(line)

            image_path = item["messages"][0]["content"][0]["image"]

            image_path = image_path.replace(
                "../data/processed/images",
                "/content/processed/images"
            )

            question = item["messages"][0]["content"][1]["text"]
            expected_answer = item["messages"][1]["content"][0]["text"]

            examples.append({
                "image_path": image_path,
                "question": question,
                "expected_answer": expected_answer
            })

    return examples

# Running the full baseline evaluation
if __name__ == "__main__":

    print("Loading base model...")
    model, processor = load_base_model()

    print("Loading validation data...")
    val_examples = load_validation_data()
    print(f"Loaded {len(val_examples)} validation examples")

    correct_count = 0
    total_count = len(val_examples)

    # Looping through every validation example and testing the model
    for i, example in enumerate(val_examples):
        model_answer = ask_model(
            model, processor, example["image_path"], example["question"]
        )
        torch.cuda.empty_cache()
        gc.collect()
        expected = example["expected_answer"].lower().strip()
        predicted = model_answer.lower().strip()

        is_correct = expected in predicted

        if is_correct:
            correct_count += 1

        print(f"[{i+1}/{total_count}] Q: {example['question']}")
        print(f"   Expected: {example['expected_answer']}")
        print(f"   Model said: {model_answer}")
        print(f"   Correct: {is_correct}")
        print("---")

    # The report
    accuracy = (correct_count / total_count) * 100
    print(f"\nBASELINE ACCURACY: {correct_count}/{total_count} = {accuracy:.1f}%")