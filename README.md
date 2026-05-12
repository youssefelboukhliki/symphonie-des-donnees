# Symphonie des données

Plateforme intelligente de gestion du cycle de vie des données développée avec Flask, SQLite et Python Machine Learning.

## Description

Ce projet permet de :

- importer des images et fichiers,
- gérer les métadonnées,
- transformer et traiter les données,
- créer des datasets versionnés,
- entraîner des modèles de Machine Learning,
- effectuer des prédictions,
- superviser le pipeline via des logs et un dashboard.

Le projet a été réalisé dans le cadre d’un projet universitaire en ingénierie informatique et intelligence artificielle.

---

# Technologies utilisées

- Python
- Flask
- SQLite
- Scikit-learn
- NumPy
- Pillow (PIL)
- HTML / CSS / JavaScript

---

# Fonctionnalités principales

## Gestion des fichiers
- Importation d’images
- Validation des formats
- Stockage des fichiers
- Gestion des métadonnées

## Traitement des données
- Resize automatique des images
- Transformation des données
- Historique des transformations

## Gestion des datasets
- Création de datasets
- Gestion des versions
- Split train / validation / test

## Machine Learning
- Extraction de features
- Entraînement de modèles
- Évaluation avec accuracy
- Sauvegarde des modèles

## Prédiction
- Chargement d’un modèle entraîné
- Analyse d’une nouvelle image
- Retour de la catégorie prédite

## Supervision
- Logs des actions
- Dashboard analytique
- Historique des modèles

---

# Architecture du projet

```text
symphonie-des-donnees/
│
├── app.py
├── database.db
│
├── models/
│   └── train_model.py
│
├── services/
│   ├── db.py
│   ├── file_service.py
│   ├── model_service.py
│   ├── prediction_service.py
│   └── utils.py
│
├── static/
│   ├── style.css
│   └── scripts.js
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── upload.html
│   ├── datasets.html
│   ├── dataset_detail.html
│   ├── dashboard.html
│   ├── training.html
│   ├── prediction.html
│   └── logs.html
│
├── uploads/
│   ├── raw/
│   ├── processed/
│   └── predictions/
│
└── README.md
