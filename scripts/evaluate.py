"""Compare les architectures en validation croisée groupée, sans doublons.

`--leaky` rejoue en plus le protocole d'origine (doublons + split aléatoire).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from cardio_ai.config import CLASSES, DATA_DIR, REPORTS_DIR, SEED
from cardio_ai.data import load_clean_dataset, load_dataset
from cardio_ai.training import fit, predict

SETTINGS = {  # nom : (architecture, époques, augmentation, pondération)
    "notebook": ("notebook", 19, False, False),
    "compact": ("compact", 80, True, True),
    "efficientnet": ("efficientnet", 40, True, True),
}


def bootstrap(y, probs, groups, metric, n=1000):
    """Intervalle à 95 % par rééchantillonnage des groupes."""
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        values.append(metric(y[idx], probs[idx]))
    return [round(float(v), 3) for v in np.nanpercentile(values, [2.5, 97.5])]


def mi_recall(y, probs):
    mi = y == CLASSES.index("MI")
    return np.nan if not mi.any() else (probs[mi].argmax(1) == CLASSES.index("MI")).mean()


def summarize(y, probs, groups):
    pred = probs.argmax(1)
    metrics = {
        "accuracy": lambda a, p: (p.argmax(1) == a).mean(),
        "balanced_accuracy": lambda a, p: np.nanmean(
            [(p[a == k].argmax(1) == k).mean() if (a == k).any() else np.nan
             for k in range(len(CLASSES))]),
        "mi_recall": mi_recall,
    }
    out = {name: {"value": round(float(f(y, probs)), 3), "ci95": bootstrap(y, probs, groups, f)}
           for name, f in metrics.items()}
    out["macro_f1"] = round(float(f1_score(y, pred, average="macro")), 3)
    out["macro_auc_ovr"] = round(float(roc_auc_score(y, probs, multi_class="ovr")), 3)
    return out


def cross_validate(name, x, y, groups, seed):
    arch, epochs, augment, balanced = SETTINGS[name]
    probs = np.zeros((len(y), len(CLASSES)), np.float32)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for k, (train, test) in enumerate(folds.split(x, y, groups)):
        assert not set(groups[train]) & set(groups[test])
        model = fit(arch, x[train], y[train], epochs, seed + k, augment, balanced)
        probs[test] = predict(model, x[test])
        score = balanced_accuracy_score(y[test], probs[test].argmax(1))
        print(f"  {name} seed={seed} fold={k} bal_acc={score:.3f}", flush=True)
    return probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--models", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--leaky", action="store_true")
    args = parser.parse_args()
    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / "cv_results.json"
    results = json.loads(out.read_text()) if out.exists() else {}

    if args.leaky:
        x, y, *_ = load_dataset(args.data)
        train, rest = train_test_split(np.arange(len(y)), test_size=0.15, random_state=42)
        test, _ = train_test_split(rest, test_size=0.5, random_state=42)
        model = fit("notebook", x[train], y[train], 19, augment=False, balanced=False)
        acc = float((predict(model, x[test]).argmax(1) == y[test]).mean())
        results["notebook_protocole_origine_avec_fuite"] = {"accuracy": round(acc, 3),
                                                            "n_test": len(test)}
        print("protocole d'origine (fuite):", acc, flush=True)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    x, y, groups, _, _ = load_clean_dataset(args.data)
    for name in args.models:
        runs = [cross_validate(name, x, y, groups, SEED + 100 * r) for r in range(args.repeats)]
        summary = [summarize(y, p, groups) for p in runs]
        # Chaque répétition est un modèle unique par ECG : pas d'ensemble flatteur.
        results[name] = {
            "repeats": summary,
            "mean": {m: round(float(np.mean([s[m]["value"] if isinstance(s[m], dict) else s[m]
                                             for s in summary])), 3) for m in summary[0]},
            "confusion_first_repeat": confusion_matrix(y, runs[0].argmax(1)).tolist(),
            "report_first_repeat": classification_report(
                y, runs[0].argmax(1), target_names=CLASSES, output_dict=True, zero_division=0),
        }
        np.savez(REPORTS_DIR / f"oof_{name}.npz", probs=np.stack(runs), y=y, groups=groups)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
        print(name, results[name]["mean"], flush=True)


if __name__ == "__main__":
    main()
