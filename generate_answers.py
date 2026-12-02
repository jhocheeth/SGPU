"""
Step 1: sample answers from Qwen2.5-VL-3B-Instruct on OK-VQA.

Each question is asked 20 times (temperature 1.0, top-p 0.9, top-k 50) and one
JSON line is written per question:

    {"id", "question", "answer", "model answers"}

"question" is the prompt given to the model, "answer" the OK-VQA reference answers.

Usage:   python generate_answers.py --split {train,val} --okvqa_root /path/to/okvqa
Reads    <okvqa_root>/{split}2014_questions.json, {split}2014_annotations.json, {split}2014/*.jpg
Writes   data/{split}_answers.jsonl
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
N_ANSWERS = 20
SEED = 42
DATA_DIR = Path(__file__).resolve().parent / "data"


@torch.no_grad()
def sample_answers(model, processor, image, prompt):
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device, dtype=model.dtype)
    out = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=True,
        temperature=1.0,
        top_p=0.9,
        top_k=50,
        num_return_sequences=N_ANSWERS,
        pad_token_id=processor.tokenizer.eos_token_id,
    )
    return [a.strip() for a in processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["train", "val"])
    parser.add_argument("--okvqa_root", required=True, type=Path)
    args = parser.parse_args()
    root, split = args.okvqa_root, args.split

    with open(root / f"{split}2014_questions.json") as f:
        questions = json.load(f)["questions"]
    with open(root / f"{split}2014_annotations.json") as f:
        references = {a["question_id"]: sorted({x["raw_answer"] for x in a["answers"]})
                      for a in json.load(f)["annotations"]}

    set_seed(SEED)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")
    processor = AutoProcessor.from_pretrained(MODEL)

    DATA_DIR.mkdir(exist_ok=True)
    with open(DATA_DIR / f"{split}_answers.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(tqdm(questions, desc=split)):
            image_path = root / f"{split}2014" / f"COCO_{split}2014_{q['image_id']:012d}.jpg"
            image = Image.open(image_path).convert("RGB").resize((256, 256))
            prompt = "In a short answer. " + q["question"]
            entry = {
                "id": str(i),
                "question": prompt,
                "answer": references[q["question_id"]],
                "model answers": sample_answers(model, processor, image, prompt),
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
