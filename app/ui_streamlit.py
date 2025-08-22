import streamlit as st
import pandas as pd
import requests
from pathlib import Path
import subprocess
import sys
import threading
import time

st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("🎬 Movie Recommendation System")
st.caption("Hybrid (content + item-kNN) • API + Streamlit UI")

# Helper to ensure models exist: run training if not found
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
if not (MODELS_DIR / "content_tfidf.pkl").exists() or not (MODELS_DIR / "knn_model.pkl").exists():
    st.info("Training models for the first time...")
    subprocess.run([sys.executable, "src/train_hybrid.py"], check=True)

# Start FastAPI locally if not running
def ping_api(url):
    try:
        r = requests.get(url, timeout=0.5)
        return r.status_code == 200
    except Exception:
        return False

API_BASE = "http://127.0.0.1:8000"
if not ping_api(API_BASE + "/users"):
    st.info("Starting local API server...")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api:app", "--port", "8000"])
    time.sleep(1.5)

st.sidebar.header("Controls")
users = requests.get(API_BASE + "/users").json()["users"]
selected_user = st.sidebar.selectbox("Select user", users)
all_movies = pd.DataFrame(requests.get(API_BASE + "/movies").json())
movie_query = st.sidebar.text_input("Search movie")
if movie_query:
    movies_search = pd.DataFrame(requests.get(API_BASE + "/movies", params={"q": movie_query}).json())
else:
    movies_search = all_movies.copy()

anchor = st.sidebar.selectbox("Anchor movie (content/hybrid)", movies_search["title"].tolist())
anchor_id = int(movies_search[movies_search["title"] == anchor]["movieId"].iloc[0])
top_k = st.sidebar.slider("Top K", 5, 20, 10)
w_content = st.sidebar.slider("Hybrid weight — Content", 0.0, 1.0, 0.5)
w_collab = 1.0 - w_content

st.write("### Popular Movies")
st.dataframe(all_movies.head(10))

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🔎 Content-based")
    res = requests.post(API_BASE + "/recommend/content", json={"movie_id": anchor_id, "k": top_k}).json()
    st.dataframe(pd.DataFrame(res))

with col2:
    st.subheader("🧑‍🤝‍🧑 Collaborative (item-kNN)")
    res = requests.post(API_BASE + "/recommend/collab", json={"user_id": selected_user, "k": top_k}).json()
    st.dataframe(pd.DataFrame(res))

with col3:
    st.subheader("⚡ Hybrid")
    # temporarily adjust hybrid weights by calling API directly is not implemented; compute locally as a demo
    # For simplicity, call content/collab then blend in UI (same logic)
    c = pd.DataFrame(requests.post(API_BASE + "/recommend/content", json={"movie_id": anchor_id, "k": 100}).json())
    u = pd.DataFrame(requests.post(API_BASE + "/recommend/collab", json={"user_id": selected_user, "k": 100}).json())
    c = c[["movieId","score"]].rename(columns={"score":"c"})
    if "score" not in u.columns:
        u["score"] = list(reversed(range(len(u))))
    u = u[["movieId","score"]].rename(columns={"score":"u"})
    movies = pd.DataFrame(requests.get(API_BASE + "/movies").json())
    df = movies.merge(c, on="movieId", how="left").merge(u, on="movieId", how="left")
    for col in ["c","u"]:
        df[col] = df[col].fillna(0)
        mx, mn = df[col].max(), df[col].min()
        if mx > mn:
            df[col] = (df[col]-mn)/(mx-mn)
        else:
            df[col] = 0
    df["hybrid"] = w_content*df["c"] + w_collab*df["u"]
    st.dataframe(df.sort_values("hybrid", ascending=False).head(top_k)[["movieId","title","genres","hybrid"]])

st.success("Ready. Try different users, anchor movies, and K values.")
