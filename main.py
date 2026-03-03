from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import random

app = FastAPI(title="CineMatch API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load Data ──────────────────────────────────────────────
movies = pd.read_csv("movies.csv").fillna("")
links  = pd.read_csv("links.csv").fillna("")

movies = movies.merge(links, on="movieId", how="left")
movies["tmdbId"] = movies["tmdbId"].astype(str).str.split(".").str[0]
movies["combined"] = movies["title"] + " " + movies["genres"].str.replace("|", " ")

# ── TF-IDF ─────────────────────────────────────────────────
tfidf  = TfidfVectorizer(stop_words="english")
matrix = tfidf.fit_transform(movies["combined"])

# ── OMDB ───────────────────────────────────────────────────
OMDB_KEY = "da5969c7"

MOOD_MAP = {
    "Happy":     ["Comedy", "Family", "Adventure"],
    "Sad":       ["Drama", "Biography"],
    "Romantic":  ["Romance"],
    "Thrilling": ["Thriller", "Action", "Crime"],
    "Scary":     ["Horror", "Mystery"],
}

def fetch_omdb(title: str):
    clean = title.split("(")[0].strip()
    try:
        r = requests.get(
            f"http://www.omdbapi.com/?t={clean}&apikey={OMDB_KEY}", timeout=5
        ).json()
        if r.get("Response") == "True":
            ratings = {x["Source"]: x["Value"] for x in r.get("Ratings", [])}
            return {
                "poster":   r.get("Poster", ""),
                "year":     r.get("Year", ""),
                "rating":   r.get("imdbRating", "N/A"),
                "imdbId":   r.get("imdbID", ""),
                "plot":     r.get("Plot", ""),
                "ratings":  ratings,
            }
    except:
        pass
    return {"poster": "", "year": "", "rating": "N/A", "imdbId": "", "plot": "", "ratings": {}}


def movie_row_to_dict(row):
    info = fetch_omdb(row["title"])
    genres_list = [g for g in row["genres"].split("|") if g]
    return {
        "movieId": int(row["movieId"]) if row["movieId"] else 0,
        "title":   row["title"],
        "genres":  genres_list,
        "tmdbId":  str(row["tmdbId"]),
        **info,
    }


# ── Routes ─────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "CineMatch API is running 🎬"}


@app.get("/recommend")
def recommend(movie: str = Query(...), top_n: int = 12):
    mask = movies["title"].str.lower().str.contains(movie.lower(), na=False)
    idx_list = movies[mask].index
    if len(idx_list) == 0:
        return {"results": [], "message": "Movie not found"}

    idx = idx_list[0]
    scores = cosine_similarity(matrix[idx], matrix).flatten()
    top_idx = scores.argsort()[::-1][1: top_n + 1]
    results = [movie_row_to_dict(movies.iloc[i]) for i in top_idx]
    return {"results": results, "query": movies.iloc[idx]["title"]}


@app.get("/genre")
def by_genre(genre: str = Query(...), top_n: int = 15):
    mask = movies["genres"].str.lower().str.contains(genre.lower(), na=False)
    filtered = movies[mask]
    if filtered.empty:
        return {"results": [], "message": "No movies found for this genre"}
    sample = filtered.sample(n=min(top_n, len(filtered)))
    results = [movie_row_to_dict(row) for _, row in sample.iterrows()]
    return {"results": results}


@app.get("/mood")
def by_mood(mood: str = Query(...), top_n: int = 15):
    keywords = MOOD_MAP.get(mood, [])
    if not keywords:
        return {"results": [], "message": "Unknown mood"}
    mask = movies["genres"].apply(
        lambda g: any(k.lower() in g.lower() for k in keywords)
    )
    filtered = movies[mask]
    if filtered.empty:
        return {"results": [], "message": "No movies found"}
    sample = filtered.sample(n=min(top_n, len(filtered)))
    results = [movie_row_to_dict(row) for _, row in sample.iterrows()]
    return {"results": results}


@app.get("/genres")
def list_genres():
    all_genres = sorted({
        g for sub in movies["genres"].str.split("|") for g in sub if g
    })
    return {"genres": all_genres}


@app.get("/search")
def search(q: str = Query(...)):
    mask = movies["title"].str.lower().str.contains(q.lower(), na=False)
    results = movies[mask].head(10)[["movieId", "title", "genres"]].to_dict("records")
    return {"results": results}
