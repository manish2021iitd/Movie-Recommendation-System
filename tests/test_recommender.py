from src.utils import load_datasets
from src.recommender import ContentRecommender, ItemKNNRecommender, HybridRecommender
from src.utils import MODELS_DIR

def test_training_and_inference():
    movies, ratings = load_datasets()
    content = ContentRecommender().fit(movies)
    collab = ItemKNNRecommender().fit(ratings, movies, k=10)
    # content sim
    m0 = int(movies.iloc[0]["movieId"])
    sim = content.recommend_similar_movies(movies, m0, k=5)
    assert not sim.empty
    # collab user recs
    u0 = int(ratings["userId"].iloc[0])
    rec = collab.recommend_for_user(u0, ratings, movies, k=5)
    assert not rec.empty
    # hybrid
    hybrid = HybridRecommender(content, collab).recommend(u0, m0, movies, ratings, k=5)
    assert not hybrid.empty
