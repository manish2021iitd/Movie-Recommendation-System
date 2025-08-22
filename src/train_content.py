from pathlib import Path
from .utils import load_datasets, MODELS_DIR
from .recommender import ContentRecommender

def main():
    movies, ratings = load_datasets()
    model = ContentRecommender().fit(movies)
    model.save(MODELS_DIR)
    print("Saved content model to", MODELS_DIR/"content_tfidf.pkl")

if __name__ == "__main__":
    main()
