# GP uncertainty estimation from answer-similarity eigenvalues

This repository reproduces SGPU (Semantic Gaussian Process Uncertainty), the
method introduced in [Improving Semantic Uncertainty Quantification in LVLMs
with Semantic Gaussian Processes](https://arxiv.org/abs/2512.14177), published
in the main conference proceedings of AAAI 2027, and shows
how to run the full pipeline on one example setting: Qwen2.5-VL-3B-Instruct on
OK-VQA.

For each OK-VQA question, Qwen2.5-VL-3B-Instruct is sampled 20 times. The 20 answers are embedded with
the sentence encoder all-MiniLM-L6-v2. The sorted eigenvalues of their
cosine-similarity matrix are the features of a Gaussian-process classifier,
which predicts whether the model answers correctly.

## Pipeline

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1. Sample answers | `generate_answers.py` | OK-VQA images + annotations | `data/{split}_answers.jsonl` |
| 2. Judge correctness | `judge_answers.py` | `data/{split}_answers.jsonl` | `data/{split}_labels.json` |
| 3. Similarity matrices | `collect.py` | `data/{split}_answers.jsonl` | `data/{split}_sim_matrices.json` |
| 4. Train GP | `GP_training.py` | `data/train_sim_matrices.json`, `data/train_labels.json` | `models/gp.pkl`, `results/kernel_sweep.csv` |
| 5. Evaluate | `GP_eval.py` | `data/val_sim_matrices.json`, `data/val_labels.json`, `models/gp.pkl` | `results/val_metrics.csv` |

`data/` contains the outputs of steps 1–3, so the paper's numbers can be
reproduced by running only steps 4 and 5:

```bash
python GP_training.py
python GP_eval.py
```

To regenerate everything from scratch:

```bash
python generate_answers.py --split train --okvqa_root /path/to/okvqa
python generate_answers.py --split val   --okvqa_root /path/to/okvqa
python judge_answers.py --split train
python judge_answers.py --split val
python collect.py
python GP_training.py
python GP_eval.py
```

`--okvqa_root` must contain `{split}2014_questions.json`,
`{split}2014_annotations.json` and the COCO images in `{split}2014/`.

## Labels

Each sampled answer is labelled correct (1) or incorrect (0) by an LLM judge,
which compares it with the OK-VQA reference answers. A question's label is the
majority vote over its 20 answers.

- **Train labels** (`data/train_labels.json`): **Llama-3.1-8B-Instruct**
- **Val labels** (`data/val_labels.json`): **Llama-3.1-70B-Instruct**

The GP is trained and evaluated on labels from different judges, so the
evaluation does not reward reproducing the training judge's own decisions
(no circular dependency).

## GP training

The training questions are class-balanced by undersampling and 4000 of them
are kept. The features are standardised. The kernel (10 Matern / RBF /
RationalQuadratic candidates, each with fixed or optimised hyperparameters) is
chosen by AUROC on an 80/20 split of the training set (`results/kernel_sweep.csv`),
then refit on all 4000 questions.

## Expected result (val, 70B labels, n = 5000)

| AUROC | 95% CI | AUARC | ECE |
|---|---|---|---|
| 0.841 | ± 0.011 | 0.800 | 0.086 |

`GP_training.py` trains the GP deterministically (seed 42) and reproduces these numbers.

## Reproducibility notes

- Steps 1 and 2 run large models on GPU. Answer sampling is seeded, but GPU
  and library differences mean that regenerated answers and labels can differ
  slightly from the files in `data/`. Treat `data/` as the reference.
- Steps 3–5 are deterministic given `data/`.

## Requirements

Python ≥ 3.10, `torch`, `transformers` (≥ 4.49, for Qwen2.5-VL),
`sentence-transformers`, `scikit-learn`, `numpy`, `joblib`, `pillow`, `tqdm`.
