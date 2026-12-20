import json
import logging
import pickle
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config():
    with open("configs/config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train(config):

    df = pd.read_csv(config["data"]["processed_path"])

    seed = config["model"]["seed"]

    train_df, test_df = train_test_split(
        df,
        test_size=config["data"]["test_size"],
        random_state=seed
    )

    # Modele baseline : moyenne des notes par film
    movie_means = train_df.groupby(
        "movie_id"
    )["rating_normalized"].mean()

    # Prediction
    predictions = test_df["movie_id"].map(
        movie_means
    ).fillna(0.5)

    # Evaluation
    rmse = np.sqrt(
        mean_squared_error(
            test_df["rating_normalized"],
            predictions
        )
    )

    logger.info(f"RMSE : {rmse:.4f}")

    # Sauvegarde du modele
    Path("models").mkdir(exist_ok=True)

    with open("models/recommender.pkl", "wb") as f:
        pickle.dump(movie_means, f)

    # Sauvegarde des metriques
    metrics = {"rmse": float(rmse)}

    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return rmse, movie_means


if __name__ == "__main__":

    config = load_config()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment("recommender-baseline")

    with mlflow.start_run(run_name="baseline-mean"):

        mlflow.log_params(config["model"])
        mlflow.log_param("algorithm", "mean_per_movie")
        mlflow.log_param("test_size", config["data"]["test_size"])

        rmse, model = train(config)

        mlflow.log_metric("rmse", float(rmse))

        mlflow.log_artifact("models/recommender.pkl")
        mlflow.log_artifact("models/metrics.json")

        logger.info("Run MLflow enregistre !")