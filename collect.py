"""
Step 3: cosine-similarity matrix of the 20 sampled answers of each question.

Answers are embedded with the sentence encoder all-MiniLM-L6-v2.

Usage:   python collect.py
Reads    data/{train,val}_answers.jsonl
Writes   data/{train,val}_sim_matrices.json   {id: 20x20 similarity matrix}
"""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
DATA_DIR = Path(__file__).resolve().parent / "data"


def main():
    embedder = SentenceTransformer(EMBEDDER)
    for split in ("train", "val"):
        with open(DATA_DIR / f"{split}_answers.jsonl", encoding="utf-8") as f:
            entries = [json.loads(line) for line in f]
        matrices = {}
        for entry in tqdm(entries, desc=split):
            sim = np.clip(cosine_similarity(embedder.encode(entry["model answers"])), -1.0, 1.0)
            matrices[entry["id"]] = sim.astype(np.float32).tolist()
        with open(DATA_DIR / f"{split}_sim_matrices.json", "w") as f:
            json.dump(matrices, f)


if __name__ == "__main__":
    main()
