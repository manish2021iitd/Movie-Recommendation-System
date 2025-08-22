from pathlib import Path
from .utils import load_datasets, MODELS_DIR
from .recommender import ItemKNNRecommender

def main():
    movies, ratings = load_datasets()
    model = ItemKNNRecommender().fit(ratings, movies, k=15)
    model.save(MODELS_DIR)
    print("Saved kNN model to", MODELS_DIR/"knn_model.pkl")

if __name__ == "__main__":
    main()
