# Serve the model as a web API — accepts an image + question, returns the model's answer.

from fastapi import FastAPI, File, UploadFile, Form
from PIL import Image
import io
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from fastapi.responses import FileResponse

app = FastAPI()

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")
# Load the model ONCE when the server starts — not per request, as it will make every API call very slow.

print("Loading model, please wait...")

model_id = "Qwen/Qwen2-VL-2B-Instruct"

model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float32,
    device_map=None 
).to("cpu")

processor = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28)

print("Model loaded. Server ready.")

@app.get("/health")
def health_check():
    return {"status": "ok"}


# Ask endpoint: accepts an uploaded image + a question, returns the model's answer.

@app.post("/ask")
async def ask_question(
    image: UploadFile = File(...),   # the uploaded image file
    question: str = Form(...)         # the question, sent as form data
):
    # Read the uploaded image bytes and convert to a PIL Image, the format model expects
    image_bytes = await image.read()
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # The chat-style message structure
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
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
        generated_ids = model.generate(**inputs, max_new_tokens=100)

    trimmed_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
    answer = processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0]

    return {"question": question, "answer": answer.strip()}
