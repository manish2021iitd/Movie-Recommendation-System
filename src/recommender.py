from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import joblib

from .utils import load_datasets, MODELS_DIR

@dataclass
class ContentRecommender:
    tfidf: Optional[TfidfVectorizer] = None
    item_matrix: Optional[np.ndarray] = None
    movie_index: Optional[pd.Index] = None

    def fit(self, movies: pd.DataFrame):
        corpus = (movies["genres"].fillna("") + " " + movies["overview"].fillna("")).values
        self.tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=1, stop_words="english")
        self.item_matrix = self.tfidf.fit_transform(corpus)
        self.movie_index = movies["movieId"]
        return self

    def save(self, path: Path = MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"tfidf": self.tfidf, "movie_index": self.movie_index}, path / "content_tfidf.pkl")

    def load(self, path: Path = MODELS_DIR):
        bundle = joblib.load(path / "content_tfidf.pkl")
        self.tfidf = bundle["tfidf"]
        self.movie_index = bundle["movie_index"]
        return self

    def recommend_similar_movies(self, movies: pd.DataFrame, movie_id: int, k: int = 10) -> pd.DataFrame:
        if self.item_matrix is None:
            corpus = (movies["genres"].fillna("") + " " + movies["overview"].fillna("")).values
            self.item_matrix = self.tfidf.transform(corpus)
        idx = movies.index[movies["movieId"] == movie_id]
        if len(idx) == 0:
            raise ValueError(f"movie_id {movie_id} not found")
        idx = idx[0]
        sims = cosine_similarity(self.item_matrix[idx], self.item_matrix).ravel()
        top_idx = sims.argsort()[::-1]
        top_idx = [i for i in top_idx if movies.iloc[i]["movieId"] != movie_id][:k]
        result = movies.iloc[top_idx].copy()
        result["score"] = sims[top_idx]
        return result[["movieId","title","genres","score"]]

@dataclass
class ItemKNNRecommender:
    model: Optional[NearestNeighbors] = None
    movie_features: Optional[np.ndarray] = None
    movie_ids: Optional[np.ndarray] = None
    user_item: Optional[pd.DataFrame] = None

    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame, k: int = 20):
        # Build item feature vectors: average user ratings vector (sparse-like using pivot)
        ui = ratings.pivot_table(index="userId", columns="movieId", values="rating")
        ui_centered = ui.sub(ui.mean(axis=1), axis=0).fillna(0.0)
        item_matrix = ui_centered.T  # items x users
        self.movie_ids = item_matrix.index.values
        self.movie_features = item_matrix.values
        nn = NearestNeighbors(n_neighbors=min(k, len(self.movie_ids)), metric="cosine", algorithm="brute")
        nn.fit(self.movie_features)
        self.model = nn
        self.user_item = ui  # keep for user history
        return self

    def save(self, path: Path = MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"movie_ids": self.movie_ids,
                     "movie_features": self.movie_features,
                     "user_item_columns": list(self.user_item.columns)}, path / "knn_model.pkl")

    def load(self, path: Path = MODELS_DIR):
        bundle = joblib.load(path / "knn_model.pkl")
        self.movie_ids = np.array(bundle["movie_ids"])
        self.movie_features = np.array(bundle["movie_features"])
        nn = NearestNeighbors(metric="cosine", algorithm="brute")
        nn.fit(self.movie_features)
        self.model = nn
        # user_item is only used for columns; we won't need full matrix at inference
        return self

    def recommend_for_user(self, user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame, k: int = 10) -> pd.DataFrame:
        user_hist = ratings[ratings["userId"] == user_id][["movieId","rating"]]
        if user_hist.empty:
            # cold start: fallback to global top by mean rating
            top = ratings.groupby("movieId")["rating"].mean().sort_values(ascending=False)
            top = top.index.tolist()
            recs = movies[movies["movieId"].isin(top)].copy()
            recs["score"] = recs["movieId"].map(top.index.get_indexer)  # rough ordering
            return recs.sort_values("score").head(k)[["movieId","title","genres"]]
        # score candidate items by weighted sum of similarities to items the user liked
        liked = user_hist.sort_values("rating", ascending=False).head(5)["movieId"].values
        candidate_scores: Dict[int, float] = {}
        for m in liked:
            if m not in self.movie_ids:
                continue
            idx = int(np.where(self.movie_ids == m)[0][0])
            distances, indices = self.model.kneighbors(self.movie_features[idx].reshape(1,-1), n_neighbors=min(15, len(self.movie_ids)))
            sims = 1 - distances.ravel()
            neigh_ids = self.movie_ids[indices.ravel()]
            for nid, sim in zip(neigh_ids, sims):
                if nid in liked:
                    continue
                candidate_scores[int(nid)] = candidate_scores.get(int(nid), 0.0) + float(sim)
        if not candidate_scores:
            return movies.sample(min(k, len(movies)), random_state=0)[["movieId","title","genres"]]
        scored = pd.DataFrame(list(candidate_scores.items()), columns=["movieId","score"])
        out = scored.merge(movies, on="movieId").sort_values("score", ascending=False).head(k)
        return out[["movieId","title","genres","score"]]

@dataclass
class HybridRecommender:
    content: ContentRecommender
    collab: ItemKNNRecommender
    w_content: float = 0.5
    w_collab: float = 0.5

    def recommend(self, user_id: Optional[int], anchor_movie_id: Optional[int], movies: pd.DataFrame, ratings: pd.DataFrame, k: int=10) -> pd.DataFrame:
        scores = pd.DataFrame({"movieId": movies["movieId"]})
        if anchor_movie_id is not None:
            c = self.content.recommend_similar_movies(movies, anchor_movie_id, k=len(movies))
            c = c[["movieId","score"]].rename(columns={"score":"c_score"})
            scores = scores.merge(c, on="movieId", how="left")
        else:
            scores["c_score"] = 0.0
        if user_id is not None:
            u = self.collab.recommend_for_user(user_id, ratings, movies, k=len(movies))
            if "score" not in u.columns:
                u["score"] = np.linspace(1, 0, len(u))  # fallback rank score
            u = u[["movieId","score"]].rename(columns={"score":"u_score"})
            scores = scores.merge(u, on="movieId", how="left")
        else:
            scores["u_score"] = 0.0
        scores["c_score"] = scores["c_score"].fillna(0)
        scores["u_score"] = scores["u_score"].fillna(0)
        # normalize
        def norm(x):
            x = x.values.astype(float)
            if np.max(x) == 0:
                return np.zeros_like(x)
            return (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-9)
        scores["c_norm"] = norm(scores["c_score"])
        scores["u_norm"] = norm(scores["u_score"])
        scores["hybrid"] = self.w_content * scores["c_norm"] + self.w_collab * scores["u_norm"]
        out = scores.merge(movies, on="movieId").sort_values("hybrid", ascending=False).head(k)
        return out[["movieId","title","genres","hybrid"]]
