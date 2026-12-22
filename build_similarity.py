"""Build movies_list.pkl and similarity_top200.pkl from movies.csv.

Preprocessing matches the original notebook:
  1. Read movies.csv
  2. Keep columns: id, title, genre, original_language, overview,
     release_date, vote_average, vote_count
  3. tags = overview + genre
  4. CountVectorizer(max_features=10000, stop_words='english')
  5. Cosine similarity between all pairs
  6. Keep only the top-200 most similar movies per title (sparse storage)

Row order of similarity_top200.pkl matches movies_list.pkl / movies.csv.
A fresh clone only needs movies.csv; run this script to regenerate
both .pkl files required by app.py.

We store top-200 instead of top-50 because P2 applies filters (genre,
year, language, rating) to the candidate pool. Filtering top-50 can
leave fewer than 5 results. Top-200 gives enough headroom while
keeping the file small (~23 MB vs 763 MB for the full matrix).
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MOVIES_CSV = os.path.join(BASE_DIR, "movies.csv")
MOVIES_PKL = os.path.join(BASE_DIR, "movies_list.pkl")
SIMILARITY_PKL = os.path.join(BASE_DIR, "similarity_top200.pkl")

TOP_N_PER_MOVIE = 200


def build_similarity():
    if not os.path.exists(MOVIES_CSV):
        print(f"ERROR: {MOVIES_CSV} not found. Aborting.")
        return False

    df = pd.read_csv(MOVIES_CSV)
    print(f"Loaded {MOVIES_CSV}: {df.shape[0]} rows")

    # Columns needed for UI, filtering and hybrid scoring
    df = df[
        [
            "id",
            "title",
            "genre",
            "original_language",
            "overview",
            "release_date",
            "vote_average",
            "vote_count",
        ]
    ]

    # Build tags: overview + genre (fill missing with empty string so
    # CountVectorizer does not crash; null rows become empty strings)
    df["tags"] = df["overview"].fillna("") + " " + df["genre"].fillna("")
    df["tags"] = df["tags"].str.strip()

    # Fill missing vote fields so scoring does not break
    df["vote_average"] = df["vote_average"].fillna(0.0)
    df["vote_count"] = df["vote_count"].fillna(0)
    df["release_date"] = df["release_date"].fillna("")
    df["genre"] = df["genre"].fillna("")
    df["original_language"] = df["original_language"].fillna("")

    new_data = df[
        [
            "id",
            "title",
            "genre",
            "original_language",
            "tags",
            "release_date",
            "vote_average",
            "vote_count",
        ]
    ]
    print(f"Tagged data: {new_data.shape[0]} rows")

    # Save movies_list.pkl
    with open(MOVIES_PKL, "wb") as f:
        pickle.dump(new_data, f)
    print(f"Saved {MOVIES_PKL}")

    cv = CountVectorizer(max_features=10000, stop_words="english")
    vectors = cv.fit_transform(new_data["tags"])

    # Compute full cosine similarity, then keep only top-200 per row
    print("Computing cosine similarity matrix...")
    similarity = cosine_similarity(vectors)
    print(f"Full matrix shape: {similarity.shape}")

    top200 = []
    n = similarity.shape[0]
    k = min(TOP_N_PER_MOVIE, n - 1)  # exclude self
    for i in range(n):
        row = similarity[i]
        # Exclude self (index i) by setting its score to -inf
        row_copy = row.copy()
        row_copy[i] = -np.inf
        top_indices = np.argpartition(row_copy, -k)[-k:]
        top_indices = top_indices[np.argsort(row_copy[top_indices])[::-1]]
        top200.append([(int(idx), float(row_copy[idx])) for idx in top_indices])
        if (i + 1) % 2000 == 0:
            print(f"  Processed {i + 1}/{n} rows")

    top200_array = np.array(top200, dtype=object)
    print(
        f"Top-200 structure: {len(top200_array)} entries, each with up to {k} neighbors"
    )

    with open(SIMILARITY_PKL, "wb") as f:
        pickle.dump(top200_array, f)

    print(f"Saved {SIMILARITY_PKL}")
    return True


if __name__ == "__main__":
    success = build_similarity()
    if not success:
        raise SystemExit(1)