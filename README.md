# Movie Recommendation System (End-to-End)

A complete, movie recommendation system featuring:
- **Content-based** recommendations (TF–IDF over plot + genres)
- **Collaborative filtering (item-based kNN)** on user ratings
- **Hybrid** blending of content and collaborative scores
- **REST API** (FastAPI) and **Web UI** (Streamlit)
- **Tiny built-in dataset** so it runs offline immediately
- Clean project structure with tests and saved models

## Project Structure
```
movie_recommender/
├── app/
│   ├── api.py                # FastAPI server
│   └── ui_streamlit.py       # Streamlit UI
├── data/
│   ├── movies.csv
│   └── ratings.csv
├── models/                   # Auto-populated by training scripts
├── src/
│   ├── recommender.py        # Recommender classes
│   ├── train_content.py      # Train content-based model
│   ├── train_collab.py       # Train collaborative kNN model
│   ├── train_hybrid.py       # Orchestrates both + saves bundle
│   └── utils.py
├── tests/
│   └── test_recommender.py
├── requirements.txt
├── run.sh
└── README.md
```

## Quickstart

### 1) Create a virtual environment and install deps
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Train (will also save models/ artifacts)
```bash
python src/train_hybrid.py
```

### 3) Launch API
```bash
uvicorn app.api:app --reload --port 8000
# Test in browser:
#   http://localhost:8000/docs
```

### 4) Launch Streamlit UI (separate terminal)
```bash
streamlit run app/ui_streamlit.py
```

### Dataset
A minimal set of 20 movies with synthetic ratings for 25 users is included under `data/` so you can run everything offline. You may replace it with MovieLens by placing their `movies.csv` and `ratings.csv` (same columns) into `data/` and re-running training.

### Notes
- Collaborative model uses **item-based kNN** with cosine similarity for simplicity and portability.
- Content model uses **TF–IDF** on `genres + overview` (bigrams included), with cosine similarity.
- Hybrid blends normalized scores from both models (weights configurable).

### Tests
```bash
pytest -q
```

### Docker (optional)
A simple Dockerfile is provided. Build and run:
```bash
docker build -t movie-recommender .
docker run -p 8000:8000 movie-recommender
```

Enjoy!