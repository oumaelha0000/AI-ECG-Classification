"""Entraîne le modèle de production sur tous les ECG uniques.

Il n'y a pas de test séparé (30 ECG MI seulement) : les performances à citer
sont celles de scripts/evaluate.py.
"""
import argparse
from pathlib import Path

from cardio_ai.config import DATA_DIR, MODEL_PATH, SEED
from cardio_ai.data import load_clean_dataset
from cardio_ai.training import fit
from evaluate import SETTINGS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--model", required=True, choices=list(SETTINGS))
    args = parser.parse_args()
    x, y, *_ = load_clean_dataset(args.data)
    arch, epochs, augment, balanced = SETTINGS[args.model]
    model = fit(arch, x, y, epochs, SEED, augment, balanced)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    # Réenregistré sans état d'optimiseur : fichier plus léger
    model.save(MODEL_PATH, include_optimizer=False)
    print(f"{MODEL_PATH} : {MODEL_PATH.stat().st_size / 1e6:.1f} Mo, {len(y)} ECG")


if __name__ == "__main__":
    main()
