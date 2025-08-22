import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

def load_datasets(movies_path=None, ratings_path=None):
    movies_path = Path(movies_path) if movies_path else DATA_DIR / "movies.csv"
    ratings_path = Path(ratings_path) if ratings_path else DATA_DIR / "ratings.csv"
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    return movies, ratings
