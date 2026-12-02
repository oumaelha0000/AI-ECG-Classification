"""Matrice de confusion (validation croisée) pour le README."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cardio_ai.config import CLASSES, REPORTS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    results = json.loads((REPORTS_DIR / "cv_results.json").read_text())
    matrix = np.array(results[args.model]["confusion_first_repeat"])
    share = matrix / matrix.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            axis.text(j, i, f"{matrix[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                      color="white" if share[i, j] > 0.55 else "#0f172a")
    axis.set_xticks(range(len(CLASSES)), CLASSES)
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set(xlabel="Prédiction", ylabel="Vraie classe",
             title="Validation croisée, ECG uniques")
    figure.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
