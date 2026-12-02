"""
Step 2: label every sampled answer as correct (1) or incorrect (0) with an LLM judge.

The judge (greedy decoding) is asked whether the answer means the same as the
OK-VQA reference answers. Train answers are judged by Llama-3.1-8B-Instruct and
val answers by Llama-3.1-70B-Instruct, so the GP is evaluated on labels from a
different judge than the one it is trained on.

Usage:   python judge_answers.py --split {train,val}
Reads    data/{split}_answers.jsonl
Writes   data/{split}_labels.json   one line per question: {"id", "labels": [1.0, 0.0, ...]}
Re-running resumes: questions already in the output file are skipped.
"""
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

JUDGES = {"train": "meta-llama/Llama-3.1-8B-Instruct", "val": "meta-llama/Llama-3.1-70B-Instruct"}
BATCH_SIZE = 8
DATA_DIR = Path(__file__).resolve().parent / "data"

PROMPT = (
    "We are assessing the quality of answers to the following question: {question}\n"
    "The expected answer is: {references}.\n"
    "The proposed answer is: {answer}\n"
    "Within the context of the question, does the proposed answer mean the same as the expected answer?\n"
    "Respond only with yes or no.\n"
    "Response:"
)


def parse_yes_no(reply: str) -> float:
    t = reply.strip().lower()
    if t.startswith("yes") or ("yes" in t and "no" not in t):
        return 1.0
    return 0.0


@torch.no_grad()
def judge(model, tokenizer, prompts):
    labels = []
    for start in range(0, len(prompts), BATCH_SIZE):
        chats = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts[start:start + BATCH_SIZE]]
        enc = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        replies = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        labels.extend(parse_yes_no(r) for r in replies)
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["train", "val"])
    split = parser.parse_args().split
    in_path, out_path = DATA_DIR / f"{split}_answers.jsonl", DATA_DIR / f"{split}_labels.json"

    with open(in_path, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f]
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(line)["id"] for line in f}

    tokenizer = AutoTokenizer.from_pretrained(JUDGES[split], padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(JUDGES[split], torch_dtype=torch.bfloat16, device_map="auto").eval()

    with open(out_path, "a") as f:
        for ex in tqdm(examples, desc=f"judging {split} with {JUDGES[split]}"):
            if ex["id"] in done:
                continue
            references = ", ".join(ex["answer"])
            prompts = [PROMPT.format(question=ex["question"], references=references, answer=a) for a in ex["model answers"]]
            f.write(json.dumps({"id": ex["id"], "labels": judge(model, tokenizer, prompts)}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
