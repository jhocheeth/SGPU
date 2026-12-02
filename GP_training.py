"""
Step 4: train the GP classifier on the sorted eigenvalues of the answer-similarity matrices.

- label of a question: majority vote of its 20 per-answer labels
- training set: classes balanced by undersampling, then 4000 questions (stratified)
- features: eigenvalues of the 20x20 similarity matrix (descending), standardised
- kernel: 10 kernels x {fixed, optimised} hyperparameters, selected by AUROC on an
  80/20 split of the training set, then refit on all 4000 training questions

Usage:   python GP_training.py
Reads    data/train_sim_matrices.json, data/train_labels.json
Writes   models/gp.pkl, results/kernel_sweep.csv
"""
import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "gp.pkl"
RESULTS_DIR = ROOT / "results"
SEED = 42
N_TRAIN = 4000

KERNELS = [
    Matern(length_scale=0.5, nu=0.5),
    Matern(length_scale=1.0, nu=0.5),
    Matern(length_scale=0.5, nu=1.5),
    Matern(length_scale=1.0, nu=1.5),
    Matern(length_scale=2.0, nu=1.5),
    Matern(length_scale=1.0, nu=2.5),
    RBF(length_scale=0.5),
    RBF(length_scale=1.0),
    RBF(length_scale=2.0),
    RationalQuadratic(length_scale=1.0, alpha=0.1),
]
OPTIMIZERS = {"fixed": None, "optimized": "fmin_l_bfgs_b"}


def load_split(split: str):
    """X: descending eigenvalues of each question's similarity matrix. y: majority-vote label
    (on a 10-10 tie, Counter.most_common returns the label of the first answer)."""
    with open(DATA_DIR / f"{split}_sim_matrices.json") as f:
        matrices = json.load(f)
    with open(DATA_DIR / f"{split}_labels.json") as f:
        labels = {e["id"]: int(Counter(e["labels"]).most_common(1)[0][0]) for e in map(json.loads, f)}
    X = np.stack([np.linalg.eigvalsh(np.asarray(m, dtype=float))[::-1] for m in matrices.values()])
    y = np.array([labels[i] for i in matrices])
    return X, y


def balance_classes(X, y):
    """Undersample the majority class to a 50/50 split."""
    rng = np.random.RandomState(SEED)
    n = np.bincount(y).min()
    keep = np.concatenate([rng.choice(np.flatnonzero(y == c), size=n, replace=False) for c in (0, 1)])
    rng.shuffle(keep)
    return X[keep], y[keep]


def make_gp(kernel, optimizer):
    return GaussianProcessClassifier(kernel=kernel, optimizer=optimizer, n_restarts_optimizer=1, random_state=SEED)


def gp_proba(model, X):
    """P(correct) from the GP latent mean and variance (probit approximation)."""
    mu, var = model.latent_mean_and_variance(X)
    return 1 / (1 + np.exp(-mu / np.sqrt(1 + np.pi ** 2 / 8 * np.clip(var, 1e-12, None))))


def main():
    X, y = balance_classes(*load_split("train"))
    X, _, y, _ = train_test_split(X, y, train_size=N_TRAIN, stratify=y, random_state=SEED)
    print(f"train: {len(y)} questions, label counts {np.bincount(y)}")

    scaler = StandardScaler().fit(X)
    X = scaler.transform(X)
    X_fit, X_sel, y_fit, y_sel = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    sweep = []
    for kernel in KERNELS:
        for hp, optimizer in OPTIMIZERS.items():
            auroc = roc_auc_score(y_sel, gp_proba(make_gp(kernel, optimizer).fit(X_fit, y_fit), X_sel))
            sweep.append((kernel, hp, auroc))
            print(f"{kernel} [{hp}]: inner-val AUROC = {auroc:.4f}")

    kernel, hp, auroc = max(sweep, key=lambda s: s[2])
    config = f"{kernel} [{hp}]"
    print(f"best: {config} (inner-val AUROC = {auroc:.4f})")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": make_gp(kernel, OPTIMIZERS[hp]).fit(X, y), "scaler": scaler, "config": config}, MODEL_PATH)

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "kernel_sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kernel", "hyperparameters", "inner_val_AUROC"])
        writer.writerows([str(k), h, f"{a:.4f}"] for k, h, a in sweep)
    print(f"saved {MODEL_PATH} and {RESULTS_DIR / 'kernel_sweep.csv'}")


if __name__ == "__main__":
    main()
