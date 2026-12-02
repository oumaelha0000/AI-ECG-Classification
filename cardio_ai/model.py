"""Architectures. Entrée : (H, W, 1) en 0-255. Sortie : softmax (probabilités)."""
import keras
from keras import layers, regularizers

from .config import CLASSES, IMG_HEIGHT, IMG_WIDTH


def augmentation():
    # Pas de flip (il inverserait le temps ou la polarité) ni de rotation forte.
    return keras.Sequential([
        layers.RandomTranslation(0.03, 0.03, fill_mode="constant"),
        layers.RandomZoom((-0.06, 0.06), (-0.06, 0.06), fill_mode="constant"),
        layers.RandomRotation(0.004, fill_mode="constant"),
    ], name="augmentation")


def notebook_cnn():
    """Architecture du notebook d'origine, conservée comme référence."""
    inputs = keras.Input((IMG_HEIGHT, IMG_WIDTH, 1))
    x = layers.Resizing(224, 224)(inputs)
    x = layers.Rescaling(1 / 255)(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    return keras.Model(inputs, layers.Dense(len(CLASSES), activation="softmax",
                                            dtype="float32")(x), name="notebook")


def compact_cnn():
    """CNN résiduel léger, sans grande couche dense."""
    l2 = regularizers.l2(1e-4)
    inputs = keras.Input((IMG_HEIGHT, IMG_WIDTH, 1))
    x = layers.Rescaling(1 / 255)(inputs)
    for i, filters in enumerate((24, 32, 64, 96, 128)):
        shortcut = layers.Conv2D(filters, 1, strides=2, use_bias=False,
                                 kernel_regularizer=l2)(x)
        x = layers.Conv2D(filters, 5 if i == 0 else 3, strides=2, padding="same",
                          use_bias=False, kernel_regularizer=l2)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          kernel_regularizer=l2)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu", name=f"block_{i}")(layers.add([x, shortcut]))
    pooled = layers.concatenate([layers.GlobalAveragePooling2D()(x),
                                 layers.GlobalMaxPooling2D()(x)])
    x = layers.Dropout(0.4)(pooled)
    return keras.Model(inputs, layers.Dense(len(CLASSES), activation="softmax",
                                            dtype="float32")(x), name="compact")


def efficientnet():
    """EfficientNetB0 pré-entraîné sur ImageNet (normalisation intégrée)."""
    inputs = keras.Input((IMG_HEIGHT, IMG_WIDTH, 1))
    x = layers.Concatenate()([inputs, inputs, inputs])
    base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                             input_tensor=x)
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.4)(x)
    return keras.Model(inputs, layers.Dense(len(CLASSES), activation="softmax",
                                            dtype="float32")(x), name="efficientnet")


MODELS = {"notebook": (notebook_cnn, 1e-3), "compact": (compact_cnn, 2e-3),
          "efficientnet": (efficientnet, 3e-4)}


def last_conv_layer(model):
    """Dernière couche à carte de caractéristiques 4D (pour Grad-CAM)."""
    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4:
            return layer
    raise ValueError("Aucune couche convolutive")
