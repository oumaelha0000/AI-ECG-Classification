"""Audit : doublons, regroupements par ID, fuite du split d'origine, raccourcis."""
import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, train_test_split

from cardio_ai.config import CLASSES, DATA_DIR, REPORTS_DIR, SEED
from cardio_ai.data import file_hashes, list_images, load_clean_dataset, read_rgb
from cardio_ai.preprocessing import preprocess


def probe(features, labels, groups):
    """Exactitude équilibrée d'une régression logistique (hasard = 0,25)."""
    model = LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    prediction = cross_val_predict(model, features, labels, groups=groups, cv=cv)
    return round(float(balanced_accuracy_score(labels, prediction)), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    paths, labels = list_images(args.data)
    hashes = np.array(file_hashes(paths))
    leaks = []
    for seed in range(50):  # split du notebook : 85 / 7,5 / 7,5, au hasard
        train, rest = train_test_split(np.arange(len(paths)), test_size=0.15, random_state=seed)
        test, _ = train_test_split(rest, test_size=0.5, random_state=seed)
        leaks.append(np.isin(hashes[test], hashes[train]).mean())

    images, y, groups, _, unique_paths = load_clean_dataset(args.data)
    headers, infos = [], []
    for path in unique_paths:
        rgb = read_rgb(path)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        headers.append(cv2.resize(255 - gray[:int(0.17 * len(gray))], (160, 32),
                                  interpolation=cv2.INTER_AREA).ravel() / 255)
        result = preprocess(rgb)
        infos.append((result.panel_found, result.ink_ratio, result.trace_extent))
    ink = np.array([i[1] for i in infos])
    mixed = sum(len(set(y[groups == g])) > 1 for g in set(groups))

    report = {
        "files": len(paths),
        "unique_images": len(y),
        "per_class": {c: {"files": int((labels == i).sum()), "unique": int((y == i).sum())}
                      for i, c in enumerate(CLASSES)},
        "copies_per_image": dict(sorted(collections.Counter(
            collections.Counter(hashes).values()).items())),
        "notebook_split_test_images_also_in_train": {
            "mean": round(float(np.mean(leaks)), 3),
            "min": round(float(min(leaks)), 3), "max": round(float(max(leaks)), 3)},
        "id_groups": len(set(groups)),
        "id_groups_with_several_classes": mixed,
        "panel_not_found": sum(not i[0] for i in infos),
        "ink_ratio_min_max": [round(float(ink.min()), 4), round(float(ink.max()), 4)],
        "trace_extent_min": round(min(i[2] for i in infos), 4),
        "shortcut_probe_balanced_accuracy": {
            "chance": 0.25,
            "header_only": probe(np.stack(headers), y, groups),
        },
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
