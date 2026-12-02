# 🫀 Cardio-AI : classification d'images ECG par Deep Learning

Classification d'images d'électrocardiogrammes (ECG 12 dérivations) en 4 classes,
avec une interface web Gradio qui affiche les scores et une explication Grad-CAM.

> ⚠️ **Prototype académique, non validé cliniquement.** Le modèle manque environ
> 1 infarctus sur 4 en validation croisée. Il ne doit pas servir à un diagnostic.

| Code | Classe | ECG uniques |
| :--- | :--- | ---: |
| **AHB** | Battement cardiaque anormal (arythmies) | 233 |
| **HMI** | Antécédent d'infarctus du myocarde | 86 |
| **MI** | Infarctus du myocarde | 30 |
| **Normal** | ECG normal | 142 |

## Résultats

Validation croisée en 5 plis, répétée 2 fois. Les doublons sont retirés, et les
ECG qui portent le même ID patient restent toujours du même côté du découpage.
Entre crochets : intervalle de confiance à 95 % (bootstrap par groupe, 1re répétition).

| Modèle | Exactitude | Exactitude équilibrée | Rappel MI | F1 macro | AUC macro |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CNN du notebook d'origine | 0,843 | 0,701 [0,66 ; 0,75] | **0,23** [0,08 ; 0,38] | 0,717 | 0,925 |
| EfficientNetB0 (ImageNet) | 0,844 | 0,821 | 0,73 | 0,800 | 0,963 |
| **CNN compact (retenu)** | **0,903** | **0,874** [0,83 ; 0,92] | **0,77** [0,64 ; 0,94] | **0,860** | **0,978** |

![Matrice de confusion](reports/confusion_matrix.png)

Le modèle livré (`models/cardio_ai.keras`, 6,2 Mo) est le CNN compact, réentraîné
sur les 491 ECG uniques. Il n'existe pas de jeu de test séparé (avec seulement
30 ECG MI, il serait trop petit) : les chiffres à citer sont ceux du tableau.
Le choix entre 3 architectures s'est fait sur ces mêmes plis, ce qui rend
l'estimation légèrement optimiste.

### Pourquoi l'ancien score de 98,57 % était faux

Le dataset Mendeley contient **928 fichiers mais seulement 491 ECG différents** :
437 fichiers sont des copies exactes, octet pour octet. Les 30 ECG MI sont
copiés 7 à 8 fois chacun. Avec le découpage aléatoire du notebook, **66 % des
images de test** (en moyenne sur 50 tirages) avaient une copie dans
l'entraînement : le modèle était évalué en partie sur des images déjà vues.

En rejouant exactement ce protocole, on retrouve **98,57 %**. Sur des ECG
réellement nouveaux, la même architecture tombe à 70 % d'exactitude équilibrée
et ne reconnaît que **23 % des infarctus**. Détails : `reports/audit.json`
et `reports/cv_results.json`.

## Ce qui a changé

- **Prétraitement commun** à l'entraînement et à l'application
  (`cardio_ai/preprocessing.py`) :
  - recadrage sur le panneau ECG, ce qui retire l'en-tête (ID patient, date) ;
  - suppression de la grille ;
  - redimensionnement en 320×544, ce qui préserve les traits fins.
- **Protocole sans fuite** : dédoublonnage par SHA-256, regroupement des ECG
  par ID patient imprimé, `StratifiedGroupKFold`, nombre d'époques fixé à l'avance.
- **Nouveau modèle** : CNN résiduel léger avec pooling global. Augmentations
  réalistes (petites translations, zoom), sans retournement, qui inverserait
  le temps.
- **Application** :
  - correction du double softmax, qui plafonnait tous les scores à 47,5 % ;
  - correction de la conversion BGR/RGB ;
  - code couleur, Grad-CAM, affichage de l'entrée réelle du modèle ;
  - refus de conclure quand l'image ne ressemble pas à un ECG.
- **Qualité** : tests automatisés (`pytest`), intégration continue GitHub
  Actions, dépendances bornées, téléchargement du dataset vérifié par checksum.

## Installation et utilisation

Testé avec Python 3.13 et TensorFlow 2.22.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                 # ouvre l'interface sur http://127.0.0.1:7860
```

Pour reproduire l'entraînement et l'évaluation :

```bash
pip install -r requirements-dev.txt
export PYTHONPATH=.
python scripts/download_data.py                  # 928 images (615 Mo), SHA-256 vérifiés
python scripts/audit_data.py                     # doublons, groupes -> reports/audit.json
python scripts/evaluate.py --leaky               # validation croisée (~1 h sur GPU)
python scripts/train_final.py --model compact    # -> models/cardio_ai.keras
python scripts/plot_results.py --model compact   # -> reports/confusion_matrix.png
pytest
```

## Structure

```text
├── app.py                  # interface Gradio
├── cardio_ai/
│   ├── config.py           # classes, chemins, taille d'entrée
│   ├── preprocessing.py    # recadrage, suppression de grille, contrôle qualité
│   ├── data.py             # chargement, dédoublonnage, groupes patients
│   ├── model.py            # architectures
│   ├── training.py         # entraînement
│   └── inference.py        # prédiction et Grad-CAM
├── scripts/                # téléchargement, audit, évaluation, entraînement final
├── tests/
├── models/cardio_ai.keras  # modèle entraîné
├── reports/                # résultats d'audit et de validation croisée
└── legacy/                 # notebook et modèle d'origine (non utilisés)
```

## Limites

- **Peu de données** : 491 ECG, dont 30 MI, issus d'un seul hôpital et d'un seul
  appareil. Les performances sur d'autres formats sont inconnues ; une photo
  ou un autre modèle d'appareil donnera probablement de mauvais résultats.
- **Groupes patients approximatifs** : l'ID imprimé sert de clé, mais
  62 groupes contiennent plusieurs classes. L'ID n'identifie donc peut-être pas
  toujours un patient. Le regroupement reste prudent : il sépare trop plutôt
  que pas assez.
- **Grad-CAM** montre où le modèle regarde, pas pourquoi. Il ne prouve pas que
  le modèle utilise des critères médicaux.
- **Raccourcis** : un test linéaire sur l'en-tête seul ne prédit presque rien
  (0,29, pour un hasard à 0,25), mais d'autres raccourcis restent possibles,
  par exemple la dérivation imprimée sur la bande de rythme.

## Écarts avec le rapport PDF

Le rapport décrit 2192 images (1754 / 438), une entrée 224×224×1, 2 couches
convolutives et 99 % d'exactitude. Aucun de ces éléments ne correspond au
dataset (928 fichiers), au notebook ni au modèle livré à l'origine. Celui-ci,
avec le prétraitement de l'ancienne application, prédisait « HMI » pour
488 ECG sur 491. Ces sections du rapport sont à mettre à jour avec les
chiffres ci-dessus.

## Données et crédits

Khan, A. H., Hussain, M. « ECG Images dataset of Cardiac Patients »,
Mendeley Data, v2, 2021. [doi:10.17632/gwbz3fsgp8.2](https://doi.org/10.17632/gwbz3fsgp8.2)
— licence CC BY 4.0. Les images ne sont pas incluses dans ce dépôt.

Équipe : Nada Assofi, Abderrahmane Hassani, Oumaima El Habti, Aymane El Badry.
Encadrement : Pr Ichrak Benamri, FSBM, année 2025/2026.
