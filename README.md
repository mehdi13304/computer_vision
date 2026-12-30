# Bottle Inspection -- QualiGlass AI

**Automated Visual Quality Inspection for Bottles using Deep Learning**

QualiGlass AI est une application d'inspection visuelle automatisée permettant d'analyser des images de bouteilles afin de détecter et d'identifier d'éventuels défauts à l'aide de **PatchCore** (par défaut), **YOLO11n** ou **YOLO26n**.

L'utilisateur importe une image de bouteille dans l'interface Streamlit, choisit le modèle d'inspection et reçoit un résultat d'analyse comprenant :

- **Statut** : `Bouteille normale` (`not_defective` dans l'API) ou `Bouteille défectueuse` (`defective` dans l'API).
- **Type de défaut** : `good`, `contamination`, `broken_large` ou `broken_small`.
- **Score d'anomalie** : estimation du niveau d'anomalie ou de confiance détecté.
- **Masque du défaut** : localisation des zones anormales sur l'image.
- **Image superposée** : visualisation du masque superposé à l'image originale.

Le projet utilise la catégorie `bottle` du dataset **MVTec AD**.

---

## Fonctionnalités

- Importation et analyse d'images de bouteilles (`jpg`, `jpeg`, `png`).
- Choix dynamique du backend d'inspection : **PatchCore**, **YOLO11n** ou **YOLO26n**.
- Détection automatique des anomalies et identification de la catégorie du défaut.
- Génération et affichage du masque des anomalies et de l'image avec superposition.
- Vérification de l'état de disponibilité des modèles via `GET /health`.
- Communication entre l'interface Streamlit et les modèles via une API REST FastAPI.

### Résultats de l'inspection

| Type de défaut | Statut API | Statut UI | Masque et superposition |
| --- | --- | --- | --- |
| `good` | `not_defective` | `Bouteille normale` | Masque vide / image originale |
| `contamination` | `defective` | `Bouteille défectueuse` | Fournis |
| `broken_large` | `defective` | `Bouteille défectueuse` | Fournis |
| `broken_small` | `defective` | `Bouteille défectueuse` | Fournis |

---

## Modèles de Deep Learning supportés

### 1. PatchCore + Classifieur de défauts (`patchcore`, par défaut)

PatchCore apprend les caractéristiques visuelles des images normales, puis détecte les écarts observés sur les images analysées :

1. Extraction des caractéristiques visuelles avec un **ResNet50** pré-entraîné sur ImageNet (`layer2` et `layer3`).
2. Construction et réduction d'une mémoire de caractéristiques (*Memory Bank*) par **Greedy Coreset Sampling**.
3. Calcul des distances L2 et génération d'une carte d'anomalies (*Anomaly Map*) et d'un masque.
4. Classification du type de défaut (`broken_large`, `broken_small`, `contamination`) par `cnn/defect_classifier.py` (avec fallback CNN via `cnn/predict.py`).

### 2. YOLO11n (`yolo`)

Pipeline en deux étapes basé sur `ultralytics` (`src/yolo_backend.py`) :
- Détection de la bouteille (*Stage 1*, poids dans `industrie/runs/product_det/weights/best.pt`, ou mode direct / fallback OpenCV via variables d'environnement).
- Segmentation du défaut sur la zone détectée (*Stage 2*, poids dans `industrie/runs/defect_seg/weights/best.pt`).

### 3. YOLO26n (`yolo26`)

Pipeline classification + segmentation basé sur `ultralytics` (`src/yolo26_backend.py`) :
- Classification du défaut (`computer vision/runs/classify/bottle_yolo26n/weights/best.pt`).
- Segmentation optionnelle du défaut (`computer vision/runs/segment/bottle_yolo26n_seg/weights/best.pt`).

---

## Architecture du projet

L'application repose sur une architecture modulaire séparant l'interface utilisateur, l'API, les backends d'inférence et les scripts d'entraînement :

```text
                  Utilisateur
                       |
                       v
              Interface Streamlit (ui/app.py)
                       |
                       | POST /predict?model=patchcore|yolo|yolo26
                       v
              API FastAPI (api/main.py)
                       |
                       v
         Routeur d'inférence (api/predictor.py)
           /           |            \
          v            v             v
     PatchCore      YOLO11n       YOLO26n
   (+ CNN/CLF)   (industrie/)  (computer vision/)
           \           |            /
            v          v           v
                 Résultats JSON
                       |
                       v
              Interface Streamlit
```

L'interface Streamlit ne charge pas directement les modèles : toutes les requêtes d'analyse passent par l'API FastAPI.

---

## Technologies utilisées

| Catégorie | Technologies |
| --- | --- |
| Langage | Python 3.11 |
| Deep Learning | PyTorch, Torchvision, Ultralytics (YOLO) |
| Anomaly Detection & ML | PatchCore (ResNet50), scikit-learn, joblib |
| Computer Vision | OpenCV, Pillow |
| API | FastAPI, Uvicorn, Pydantic |
| Interface utilisateur | Streamlit, Requests |
| Tests & CI/CD | Pytest, HTTPX, GitHub Actions |
| Dataset | MVTec AD (`bottle`) |

---

## Dataset

Le projet utilise la catégorie `bottle` du dataset **MVTec Anomaly Detection (MVTec AD)** :

| Catégorie | Description |
| --- | --- |
| `good` | Bouteille sans défaut |
| `contamination` | Présence de contamination |
| `broken_large` | Défaut de casse important |
| `broken_small` | Défaut de casse de petite taille |

**Source du dataset :** [MVTec AD -- Anomaly Detection Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)

---

## Installation et démarrage

### 1. Cloner le dépôt

```bash
git clone <REPOSITORY_URL>
cd computer_vision
```

### 2. Créer et activer l'environnement virtuel

**Windows (PowerShell) :**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS :**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Configuration (optionnel)

Copier `.env.example` vers `.env` pour personnaliser le backend par défaut (`DETECTOR_BACKEND`) ou les chemins des modèles (`MODEL_PATH`, `CNN_MODEL_PATH`, `DEFECT_CLASSIFIER_PATH`, `YOLO_*`, `YOLO26_*`).

### 5. Lancer l'API FastAPI

```bash
uvicorn api.main:app --reload --port 8001
```

La documentation interactive de l'API est disponible sur :

```text
http://127.0.0.1:8001/docs
```

### 6. Lancer l'interface Streamlit

Dans un second terminal (avec l'environnement virtuel activé) :

```bash
streamlit run ui/app.py
```

L'interface est accessible dans le navigateur à l'adresse :

```text
http://localhost:8501
```

---

## Structure du dépôt

```text
computer_vision/
├── api/                    # API FastAPI (main.py, predictor.py, schemas.py, image_utils.py)
├── ui/                     # Interface Streamlit (app.py)
├── src/                    # Backends PatchCore, YOLO11n, YOLO26n, prétraitement et visualisation
├── cnn/                    # Classifieur de défauts, modèle CNN, scripts et checkpoints
├── models/                 # Configuration et banque de mémoire PatchCore (patchcore_bottle/)
├── industrie/              # Entraînement, évaluation, notebook Colab et poids YOLO11n
├── computer vision/        # Entraînement, évaluation et poids YOLO26n
├── data/                   # Données locales (ignorées par Git)
├── app/                    # Dossier de structure (conservé pour les tests d'environnement)
├── tests/                  # Tests unitaires et d'intégration pytest
├── scripts/                # Scripts utilitaires et de diagnostic (check_setup.py, etc.)
├── docs/
│   └── cadrage/            # Fiche de cadrage du projet
├── .github/
│   └── workflows/          # Intégration continue (ci.yml)
├── .env.example            # Exemple de variables d'environnement
├── requirements.txt        # Dépendances Python
└── requirements.lock       # Versions verrouillées
```

---

## Diagnostic et tests

Vérifier l'environnement :

```bash
python scripts/check_setup.py
```

Exécuter les tests automatisés avec Pytest :

```bash
python -m pytest -v
```

---

## Membres du projet

Projet réalisé en trinôme.

| Rôle | Nom | GitHub |
| --- | --- | --- |
| Membre A | Mohamed Amine Aswab | [@MedAmineAswab](https://github.com/MedAmineAswab) |
| Membre B | Reda Moussaoui | [@MOUSSOAUIREDA](https://github.com/MOUSSOAUIREDA) |
| Membre C | Mehdi Ammal | [@mehdi13304](https://github.com/mehdi13304) |

---

**QualiGlass AI -- Deep Learning for Automated Bottle Quality Inspection**
