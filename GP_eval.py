"""
Step 5: evaluate the trained GP on the val split (labels from the Llama-3.1-70B judge).

Metrics: AUROC with 95% percentile-bootstrap CI (1000 resamples), AUARC and ECE (15 bins).

Usage:   python GP_eval.py
Reads    data/val_sim_matrices.json, data/val_labels.json, models/gp.pkl
Writes   results/val_metrics.csv
"""
import csv

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from GP_training import MODEL_PATH, RESULTS_DIR, SEED, gp_proba, load_split


def bootstrap_auroc_ci(y, proba, n_boot=1000):
    rng = np.random.RandomState(SEED)
    aurocs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y), size=len(y))
        aurocs.append(roc_auc_score(y[idx], proba[idx]))
    return np.quantile(aurocs, [0.025, 0.975])


def auarc(y, proba):
    """Area under the accuracy-rejection curve: accuracy on the q most confident
    fraction of questions, for 20 values of q in [0.1, 1]."""
    quantiles = np.linspace(0.1, 1.0, 20)
    uncertainty = -proba
    accuracies = np.array([y[uncertainty <= np.quantile(uncertainty, q)].mean() for q in quantiles])
    return float((accuracies * (quantiles[1] - quantiles[0])).sum())


def ece(y, proba, n_bins=15):
    bins = np.digitize(proba, np.linspace(0, 1, n_bins + 1)[1:-1])
    return float(sum(np.mean(bins == b) * abs(proba[bins == b].mean() - y[bins == b].mean()) for b in np.unique(bins)))


def main():
    gp = joblib.load(MODEL_PATH)
    X, y = load_split("val")
    proba = gp_proba(gp["model"], gp["scaler"].transform(X))

    auroc = roc_auc_score(y, proba)
    ci_lo, ci_hi = bootstrap_auroc_ci(y, proba)
    row = {
        "gp_config": gp["config"],
        "n_val": len(y),
        "AUROC": f"{auroc:.4f}",
        "AUROC_CI_halfwidth": f"{(ci_hi - ci_lo) / 2:.3f}",
        "AUARC": f"{auarc(y, proba):.4f}",
        "ECE": f"{ece(y, proba):.4f}",
    }
    print(row)

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "val_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
