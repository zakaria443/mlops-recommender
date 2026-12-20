# MLOps Movie Recommender

## Description

Projet MLOps de recommandation de films utilisant
le dataset MovieLens 1M.

## Technologies

- Python
- Pandas
- Scikit-learn
- MLflow
- DVC
- Git et GitHub

## Installation sous Windows

python -m venv venv

.\venv\Scripts\Activate.ps1

pip install -r requirements.txt

## Dataset

Telecharger MovieLens 1M depuis :

https://files.grouplens.org/datasets/movielens/ml-1m.zip

Extraire le dossier ml-1m dans data/raw/.

## Execution du pipeline

1. python src/data/load_data.py
2. python src/models/train.py

## MLflow

mlflow server --backend-store-uri sqlite:///mlflow.db

Interface : http://localhost:5000

## Modele

Baseline basee sur la moyenne des notes par film.

## Evaluation

Root Mean Squared Error (RMSE).