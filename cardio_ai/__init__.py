import os

# Avec TF 2.22, les optimisations oneDNN rendent l'inférence image par image
# ~80 fois plus lente sur CPU et ont provoqué des corruptions mémoire
# intermittentes. Doit être défini avant le premier import de TensorFlow.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
