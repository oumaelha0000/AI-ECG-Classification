# 🫀 Cardio-AI : Diagnostic d'Anomalies Cardiaques sur ECG par Deep Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Gradio](https://img.shields.io/badge/UI-Gradio-ff7c00)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.57%25-brightgreen)

**Cardio-AI** est un système d'aide au diagnostic médical basé sur la vision par ordinateur et le Deep Learning (CNN). Il permet de classifier automatiquement des images d'électrocardiogrammes (ECG) en **4 catégories cliniques** et intègre une interface web interactive déployable via **Gradio**.

---

## 🎯 Objectif & Classes Détectées

L'analyse manuelle des tracés ECG peut être complexe et chronophage. Ce modèle assiste les professionnels de santé en identifiant instantanément quatre états cardiaques à partir d'une simple image ECG :

| Code | Classe Clinique | Description |
| :--- | :--- | :--- |
| **Normal** | Tracés Normaux | Rythme sinusal normal sans anomalie détectée. |
| **MI** | Myocardial Infarction | Infarctus du myocarde aigu (urgence cardiaque). |
| **HMI** | History of MI | Antécédents d'infarctus du myocarde (séquelles). |
| **AHB** | Abnormal Heartbeat | Arythmies et battements cardiaques irréguliers. |

---

## 📊 Dataset

Le modèle a été entraîné et évalué sur le jeu de données public **ECG Images dataset of Cardiac Patients** :
* **Source :** [Mendeley Data (GWBZ3FSGP8 v2)](https://data.mendeley.com/datasets/gwbz3fsgp8/2)
* **Prétraitement :** Redimensionnement uniforme des images (`224x224`), normalisation des pixels et séparation stratifiée (Train / Validation / Test).

---

## 🧠 Architecture & Performances du Modèle

Le réseau de neurones convolutif (**CNN**) a été conçu avec **TensorFlow / Keras** :
* **Architecture :** Blocs convolutifs (`Conv2D` + `MaxPooling2D`), couches de régularisation (`Dropout`) pour éviter le surapprentissage (overfitting) et couches denses de classification (`Softmax`).
* **Résultats sur le jeu de test :**
  * **Accuracy globale :** `98.57%`
  * **Loss :** `0.048`

*(💡 Conseil : Ajoute ici une capture d'écran de ta matrice de confusion et de ton interface Gradio en créant un dossier `assets/` dans ton repo)*
<!-- 
![Interface Gradio](assets/demo_interface.png)
![Matrice de Confusion](assets/confusion_matrix.png) 
-->

---

## 🛠️ Structure du Projet

```text
├── interface.py            # Application web interactive (Gradio)
├── train.ipynb             # Notebook complet : prétraitement, entraînement & évaluation
├── modele_ecg_complet.h5   # Poids et architecture du modèle entraîné
├── requirements.txt        # Dépendances Python du projet
└── README.md               # Documentation du projet