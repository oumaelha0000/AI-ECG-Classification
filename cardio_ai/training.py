import keras
import numpy as np
import tensorflow as tf

from .config import CLASSES, SEED
from .model import MODELS, augmentation

BATCH = 16


def fit(name, images, labels, epochs, seed=SEED, augment=True, balanced=True):
    """Entraîne pendant un nombre FIXE d'époques (cosinus), sans regarder le test."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    build, rate = MODELS[name]
    model = build()
    steps = int(np.ceil(len(labels) / BATCH))

    data = tf.data.Dataset.from_tensor_slices((images[..., None], labels))
    data = data.shuffle(len(labels), seed=seed).batch(BATCH)
    data = data.map(lambda x, y: (tf.cast(x, tf.float32), y))
    if augment:
        aug = augmentation()
        data = data.map(lambda x, y: (aug(x, training=True), y),
                        num_parallel_calls=tf.data.AUTOTUNE)
    data = data.prefetch(2)

    schedule = keras.optimizers.schedules.CosineDecay(
        0.0, (epochs - 1) * steps, warmup_target=rate, warmup_steps=steps)
    if not augment:  # reproduit les réglages du notebook
        schedule = rate
    model.compile(keras.optimizers.Adam(schedule),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    weights = None
    if balanced:
        counts = np.bincount(labels, minlength=len(CLASSES))
        # racine carrée : compense sans sur-pondérer la trentaine d'ECG MI
        w = np.sqrt(len(labels) / (len(CLASSES) * counts))
        weights = dict(enumerate(w.tolist()))
    model.fit(data, epochs=epochs, class_weight=weights, verbose=0)
    return model


def predict(model, images):
    return np.asarray(model.predict(images[..., None].astype(np.float32),
                                    batch_size=BATCH, verbose=0))
