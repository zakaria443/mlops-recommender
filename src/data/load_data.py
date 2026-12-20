import logging
from pathlib import Path

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path="configs/config.yaml"):
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_ratings(config):
    logger.info("Chargement des donnees...")

    df = pd.read_csv(
        config["data"]["raw_path"],
        sep="::",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python"
    )

    logger.info(f"Dataset charge : {len(df)} ratings")
    logger.info(f"Users : {df['user_id'].nunique()}")
    logger.info(f"Films : {df['movie_id'].nunique()}")

    return df


def preprocess(df, config):
    df = df.dropna().drop_duplicates(
        subset=["user_id", "movie_id"]
    ).copy()

    df["rating_normalized"] = df["rating"] / 5.0

    output_path = Path(config["data"]["processed_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    logger.info(f"Donnees sauvegardees : {output_path}")

    return df


if __name__ == "__main__":
    config = load_config()
    df = load_ratings(config)
    df = preprocess(df, config)