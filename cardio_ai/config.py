"""Constantes partagées par l'entraînement et l'application."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "cardio_ai.keras"
REPORTS_DIR = ROOT / "reports"

# L'ordre définit l'indice de sortie du modèle.
CLASSES = ["AHB", "HMI", "MI", "Normal"]
CLASS_LABELS = {
    "AHB": "Battement anormal (AHB)",
    "HMI": "Antécédent d'infarctus (HMI)",
    "MI": "Infarctus du myocarde (MI)",
    "Normal": "Normal",
}

IMG_HEIGHT, IMG_WIDTH = 320, 544  # rapport proche de celui du panneau ECG
SEED = 42
