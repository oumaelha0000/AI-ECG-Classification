"""Chargement des images et regroupement par patient."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES
from .preprocessing import preprocess

# Zone de l'identifiant "ID : 168616" (fractions de la page d'origine)
ID_BOX = (0.048, 0.044, 0.125, 0.064)  # x0, y0, x1, y1


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Image illisible : {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def id_crop(rgb):
    page = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (2213, 1572))
    x0, y0, x1, y1 = ID_BOX
    crop = page[int(y0 * 1572):int(y1 * 1572), int(x0 * 2213):int(x1 * 2213)]
    return (crop < 128).astype(np.uint8)


def list_images(data_dir):
    paths, labels = [], []
    for index, name in enumerate(CLASSES):
        files = sorted(p for p in (Path(data_dir) / name).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        paths += files
        labels += [index] * len(files)
    return paths, np.array(labels)


def load_dataset(data_dir):
    """Retourne (images uint8, labels, chemins, vignettes d'ID, infos)."""
    paths, labels = list_images(data_dir)
    images, ids, info = [], [], []
    for path in paths:
        rgb = read_rgb(path)
        result = preprocess(rgb)
        images.append(result.image)
        ids.append(id_crop(rgb))
        info.append((result.panel_found, result.ink_ratio))
    return np.stack(images), labels, paths, np.stack(ids), info


def near_duplicate_pairs(images, threshold=0.95):
    """Paires de tracés quasi identiques (corrélation des images réduites)."""
    small = np.stack([cv2.resize(im, (136, 80), interpolation=cv2.INTER_AREA).ravel()
                      for im in images]).astype(np.float32)
    small -= small.mean(axis=0)  # retire ce qui est commun à toutes les pages
    small /= np.linalg.norm(small, axis=1, keepdims=True) + 1e-6
    return np.argwhere(np.triu(small @ small.T, 1) > threshold)


def same_id_pairs(ids, max_diff):
    """Paires dont l'identifiant imprimé est identique (au bruit JPEG près)."""
    flat = ids.reshape(len(ids), -1).astype(np.float32)
    ink = flat.sum(axis=1)
    diff = ink[:, None] + ink[None] - 2 * flat @ flat.T
    relative = diff / np.maximum(ink[:, None] + ink[None], 1)
    readable = ink > 0.02 * flat.shape[1]
    match = np.triu(relative < max_diff, 1) & readable[:, None] & readable[None]
    return np.argwhere(match)


def build_groups(n, *pair_lists):
    """Union-find : les images reliées par une paire partagent un groupe."""
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for pairs in pair_lists:
        for a, b in pairs:
            parent[root(int(a))] = root(int(b))
    return np.array([root(i) for i in range(n)])


def load_clean_dataset(data_dir):
    """Dataset dédoublonné : (images, labels, groupes, vignettes d'ID, chemins).

    La source contient de nombreuses copies exactes ; on garde un exemplaire par
    contenu. Les images portant le même ID imprimé partagent un groupe, afin de
    ne jamais se retrouver des deux côtés d'un split.
    """
    images, labels, paths, ids, _ = load_dataset(data_dir)
    keep = unique_indices(paths, labels)
    images, labels, ids = images[keep], labels[keep], ids[keep]
    groups = build_groups(len(keep), same_id_pairs(ids, 0.02),
                          near_duplicate_pairs(images))
    return images, labels, groups, ids, [paths[i] for i in keep]


def file_hashes(paths):
    return [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]


def unique_indices(paths, labels):
    first = {}
    for i, digest in enumerate(file_hashes(paths)):
        j = first.setdefault(digest, i)
        if labels[i] != labels[j]:
            raise ValueError(f"Même image, deux classes : {paths[i]} / {paths[j]}")
    return np.array(sorted(first.values()))
