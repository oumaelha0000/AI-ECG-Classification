"""Prétraitement unique, utilisé à l'identique par l'entraînement et l'application.

1. Localise le panneau ECG par son cadre/grille rose et le recadre. L'en-tête
   (ID patient, date, heure) est ainsi exclu : le modèle ne peut pas s'en servir.
2. Supprime la grille : on garde les pixels sombres et peu saturés.
3. Redimensionne avec INTER_AREA, qui préserve les traits fins.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .config import IMG_HEIGHT, IMG_WIDTH

WORK_WIDTH = 1600
BORDER_MARGIN = 0.008


@dataclass
class Preprocessed:
    image: np.ndarray       # (H, W) uint8, tracé clair sur fond noir
    panel: np.ndarray       # panneau recadré, RGB
    panel_found: bool
    ink_ratio: float        # part de pixels de tracé dans le panneau
    trace_extent: float     # largeur du plus long tracé continu / largeur du panneau


def to_rgb(image):
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise ValueError("Image uint8 attendue")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[..., 3:].astype(np.float32) / 255
        return (image[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Format d'image non pris en charge : {image.shape}")


def find_panel(rgb):
    """Boîte (x0, y0, x1, y1) du panneau à grille rose, ou None."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    pink = ((r - g > 12) & (r - b > 4) & (r > 140)).astype(np.float32)
    height, width = pink.shape
    rows = np.flatnonzero(pink.mean(axis=1) > 0.05)
    cols = np.flatnonzero(pink.mean(axis=0) > 0.05)
    if len(rows) == 0 or len(cols) == 0:
        return None
    x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    if (x1 - x0) < 0.5 * width or (y1 - y0) < 0.4 * height:
        return None
    return int(x0), int(y0), int(x1), int(y1)


def extract_trace(rgb):
    """Masque uint8 (255 = tracé) : pixels sombres et quasi neutres."""
    channels = rgb.astype(np.int16)
    darkest, brightest = channels.min(axis=2), channels.max(axis=2)
    return (((brightest < 130) & (brightest - darkest < 60)) * 255).astype(np.uint8)


def longest_trace(trace):
    _, _, stats, _ = cv2.connectedComponentsWithStats(trace, connectivity=8)
    widths = stats[1:, cv2.CC_STAT_WIDTH]  # 0 = fond
    return float(widths.max() / trace.shape[1]) if len(widths) else 0.0


def preprocess(image):
    rgb = to_rgb(image)
    if min(rgb.shape[:2]) < 64:
        raise ValueError("Image trop petite (64 px minimum)")
    scale = WORK_WIDTH / rgb.shape[1]
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    work_height = max(64, round(rgb.shape[0] * scale))
    rgb = cv2.resize(rgb, (WORK_WIDTH, work_height), interpolation=interpolation)

    box = find_panel(rgb)
    panel = rgb
    if box is not None:
        x0, y0, x1, y1 = box
        mx, my = round((x1 - x0) * BORDER_MARGIN), round((y1 - y0) * BORDER_MARGIN)
        panel = rgb[y0 + my:y1 - my, x0 + mx:x1 - mx]

    trace = extract_trace(panel)
    resized = cv2.resize(trace, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    return Preprocessed(resized, panel, box is not None, float((trace > 0).mean()),
                        longest_trace(trace))


def quality_warning(result):
    """Message si l'image ne ressemble pas aux ECG d'entraînement, sinon None.

    Seuils fixés à partir du dataset (voir reports/audit.json) ; ce n'est pas un
    détecteur fiable d'images hors domaine.
    """
    if not result.panel_found:
        return "Grille ECG non détectée : format différent des données d'entraînement."
    if not 0.01 <= result.ink_ratio <= 0.12:
        return "Quantité de tracé inhabituelle : vérifiez la qualité de l'image."
    if result.trace_extent < 0.15:
        return "Aucun tracé continu détecté : cette image ne ressemble pas à un ECG."
    return None
