"""Prédiction et explication Grad-CAM pour une image."""
from dataclasses import dataclass

import cv2
import numpy as np

from .config import CLASSES, MODEL_PATH
from .model import last_conv_layer
from .preprocessing import preprocess, quality_warning


@dataclass
class Prediction:
    probabilities: dict
    label: str
    trace: np.ndarray     # entrée du modèle, affichée en noir sur blanc
    heatmap: np.ndarray   # Grad-CAM superposé au panneau
    warning: str | None


class ECGClassifier:
    def __init__(self, model_path=MODEL_PATH):
        import keras
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {model_path}. Lancez scripts/train_final.py.")
        self.model = keras.models.load_model(model_path, compile=False)
        if self.model.output_shape[-1] != len(CLASSES):
            raise ValueError("Le modèle ne correspond pas à la liste des classes")
        self.cam_model = keras.Model(
            self.model.inputs, [last_conv_layer(self.model).output, self.model.output])
        self._explain = self._build_explain()

    def _build_explain(self):
        import tensorflow as tf
        cam_model = self.cam_model

        # Compilé en graphe : en mode eager, GradientTape plantait parfois sur CPU
        # (corruption mémoire ou blocage, TF 2.22).
        @tf.function(input_signature=[tf.TensorSpec([1, None, None, 1], tf.float32)],
                     autograph=False)
        def explain(batch):
            with tf.GradientTape() as tape:
                features, probabilities = cam_model(batch, training=False)
                index = tf.argmax(probabilities[0])
                # log(p) évite un gradient nul quand p est proche de 1
                score = tf.math.log(tf.gather(probabilities[0], index) + 1e-7)
            gradients = tape.gradient(score, features)
            weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
            cam = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))[0]
            return probabilities[0], cam

        return explain

    def predict(self, image):
        import tensorflow as tf
        result = preprocess(image)
        batch = tf.constant(result.image[None, ..., None], tf.float32)
        probabilities, cam = self._explain(batch)
        # le modèle se termine par softmax : ne pas en appliquer un second
        values, cam = probabilities.numpy(), cam.numpy()
        index = int(values.argmax())
        return Prediction(
            probabilities={c: float(v) for c, v in zip(CLASSES, values)},
            label=CLASSES[index],
            trace=255 - result.image,
            heatmap=overlay(result.panel, cam),
            warning=quality_warning(result),
        )


def overlay(panel, cam):
    height, width = panel.shape[:2]
    cam = cam / cam.max() if cam.max() > 0 else cam
    cam = cv2.resize(cam.astype(np.float32), (width, height))
    color = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB).astype(np.float32)
    alpha = (0.5 * cam)[..., None]
    return (panel * (1 - alpha) + color * alpha).astype(np.uint8)
