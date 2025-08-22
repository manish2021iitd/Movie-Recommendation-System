from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
from pathlib import Path

from src.utils import load_datasets, MODELS_DIR
from src.recommender import ContentRecommender, ItemKNNRecommender, HybridRecommender

app = FastAPI(title="Movie Recommendation API")

# Load data and models at startup
movies, ratings = load_datasets()
content = ContentRecommender().load(MODELS_DIR)
collab = ItemKNNRecommender().load(MODELS_DIR)
hybrid_model = HybridRecommender(content=content, collab=collab, w_content=0.5, w_collab=0.5)

class RecRequest(BaseModel):
    user_id: Optional[int] = None
    movie_id: Optional[int] = None
    k: int = 10

@app.get("/movies")
def list_movies(q: Optional[str] = None, limit: int = 50):
    df = movies.copy()
    if q:
        ql = q.lower()
        df = df[df["title"].str.lower().str.contains(ql) | df["genres"].str.lower().str.contains(ql)]
    return df.head(limit).to_dict(orient="records")

@app.get("/users")
def list_users():
    users = sorted(ratings["userId"].unique().tolist())
    return {"users": users}

@app.post("/recommend/content")
def recommend_content(req: RecRequest):
    if req.movie_id is None:
        raise HTTPException(400, "movie_id is required for content recommendations")
    res = content.recommend_similar_movies(movies, req.movie_id, k=req.k)
    return res.to_dict(orient="records")

@app.post("/recommend/collab")
def recommend_collab(req: RecRequest):
    if req.user_id is None:
        raise HTTPException(400, "user_id is required for collaborative recommendations")
    res = collab.recommend_for_user(req.user_id, ratings, movies, k=req.k)
    return res.to_dict(orient="records")

@app.post("/recommend/hybrid")
def recommend_hybrid(req: RecRequest):
    res = hybrid_model.recommend(req.user_id, req.movie_id, movies, ratings, k=req.k)
    return res.to_dict(orient="records")
