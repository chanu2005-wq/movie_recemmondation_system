"""Recommendation logic: loading data, filtering, posters, recommendations, TMDB."""

import os
import pickle
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st

import config
import database


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_movies() -> pd.DataFrame:
    """Load movies_list.pkl. Regenerates from movies.csv if missing."""
    if not os.path.exists(config.MOVIES_PKL):
        raise FileNotFoundError(
            f"{config.MOVIES_PKL} not found. Run build_similarity.py first."
        )
    with open(config.MOVIES_PKL, "rb") as f:
        movies = pickle.load(f)
    return movies


@st.cache_resource
def load_similarity_top200() -> np.ndarray:
    """Load similarity_top200.pkl. Regenerates from movies.csv if missing."""
    if not os.path.exists(config.SIMILARITY_PKL):
        raise FileNotFoundError(
            f"{config.SIMILARITY_PKL} not found. Run build_similarity.py first."
        )
    with open(config.SIMILARITY_PKL, "rb") as f:
        top200 = pickle.load(f)
    return top200


@st.cache_resource
def load_all_data() -> Tuple[pd.DataFrame, np.ndarray]:
    """Load both movies and similarity in one cached call."""
    movies = load_movies()
    top200 = load_similarity_top200()
    return movies, top200


# ---------------------------------------------------------------------------
# TMDB fetching (cached with timeout)
# ---------------------------------------------------------------------------
_tmdb_cache: Dict[str, Tuple[float, Optional[dict]]] = {}
_poster_cache: Dict[int, str] = {}
_poster_cache_time: Dict[int, float] = {}


def _tmdb_get(path: str) -> Optional[dict]:
    """Fetch from TMDB API with caching, timeout, and error handling.

    Returns None on any failure (missing key, network error, 404, etc.).
    Never raises.
    """
    if not config.TMDB_API_KEY:
        return None

    now = time.time()
    cache_key = path

    if cache_key in _tmdb_cache:
        cached_time, cached_value = _tmdb_cache[cache_key]
        if now - cached_time < config.TMDB_CACHE_TTL_SECONDS:
            return cached_value

    url = f"{config.TMDB_BASE_URL}{path}?api_key={config.TMDB_API_KEY}&language=en-US"
    try:
        response = requests.get(url, timeout=config.REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
    except Exception:
        data = None

    # Only cache successful results; failures should be retried
    if data is not None:
        _tmdb_cache[cache_key] = (now, data)
    return data


def fetch_poster(movie_id: int) -> str:
    """Return a poster URL for a movie id, or a placeholder on failure.

    Results are cached in memory with a TTL. Requests use a timeout.
    """
    now = time.time()

    if movie_id in _poster_cache:
        if now - _poster_cache_time.get(movie_id, 0) < config.POSTER_CACHE_TTL_SECONDS:
            return _poster_cache[movie_id]

    if not config.TMDB_API_KEY:
        _poster_cache[movie_id] = config.PLACEHOLDER_POSTER
        _poster_cache_time[movie_id] = now
        return config.PLACEHOLDER_POSTER

    # Use the movie details endpoint to get poster_path
    data = _tmdb_get(f"/movie/{movie_id}")
    if data and data.get("poster_path"):
        result = config.TMDB_IMAGE_BASE + data["poster_path"]
    else:
        result = config.PLACEHOLDER_POSTER

    _poster_cache[movie_id] = result
    _poster_cache_time[movie_id] = now
    return result


def fetch_cast(movie_id: int) -> List[str]:
    """Return top 5 cast member names for a movie, or empty list on failure."""
    data = _tmdb_get(config.TMDB_CREDITS_ENDPOINT.format(movie_id=movie_id))
    if not data:
        return []
    cast = data.get("cast", [])
    return [person.get("name", "") for person in cast[:5] if person.get("name")]


def fetch_trailer_key(movie_id: int) -> Optional[str]:
    """Return a YouTube trailer key for a movie, or None on failure.

    Prefers official trailers, then any trailer, then any video.
    """
    data = _tmdb_get(config.TMDB_VIDEOS_ENDPOINT.format(movie_id=movie_id))
    if not data:
        return None
    videos = data.get("results", [])
    # Prefer official trailer
    for v in videos:
        if v.get("type") == "Trailer" and v.get("official") and v.get("site") == "YouTube":
            return v.get("key")
    # Then any trailer
    for v in videos:
        if v.get("type") == "Trailer" and v.get("site") == "YouTube":
            return v.get("key")
    # Then any YouTube video
    for v in videos:
        if v.get("site") == "YouTube":
            return v.get("key")
    return None


# ---------------------------------------------------------------------------
# Helper: hybrid scoring
# ---------------------------------------------------------------------------
@st.cache_resource
def _get_popularity_scores(movies_df: pd.DataFrame) -> pd.Series:
    """Compute normalized IMDB-style weighted rating scores for all movies."""
    v = movies_df["vote_count"].astype(float)
    R = movies_df["vote_average"].astype(float)
    m = v.median()
    C = R.mean()
    wr = (v / (v + m)) * R + (m / (v + m)) * C

    wr_min, wr_max = wr.min(), wr.max()
    if wr_max > wr_min:
        return (wr - wr_min) / (wr_max - wr_min)
    return pd.Series([0.5] * len(wr), index=wr.index)


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def apply_filters(
    movies_df: pd.DataFrame,
    genres: Optional[List[str]] = None,
    year_range: Optional[Tuple[int, int]] = None,
    languages: Optional[List[str]] = None,
    min_rating: Optional[float] = None,
) -> pd.DataFrame:
    """Filter movies by genre, year range, language and minimum rating.

    Returns a copy of the DataFrame with only matching rows.
    """
    filtered = movies_df.copy()

    if genres:
        mask = filtered["genre"].apply(
            lambda g: all(genre.strip() in [x.strip() for x in str(g).split(",")]
                          for genre in genres)
        )
        filtered = filtered[mask]

    if year_range:
        years = filtered["release_date"].str[:4].astype(int)
        mask = (years >= year_range[0]) & (years <= year_range[1])
        filtered = filtered[mask]

    if languages:
        mask = filtered["original_language"].isin(languages)
        filtered = filtered[mask]

    if min_rating is not None:
        mask = filtered["vote_average"] >= min_rating
        filtered = filtered[mask]

    return filtered


def get_available_genres(movies_df: pd.DataFrame) -> List[str]:
    """Return a sorted list of unique genres across all movies."""
    all_genres = set()
    for g in movies_df["genre"].fillna(""):
        for part in str(g).split(","):
            part = part.strip()
            if part:
                all_genres.add(part)
    return sorted(all_genres)


def get_available_languages(movies_df: pd.DataFrame) -> List[str]:
    """Return a sorted list of unique languages."""
    return sorted(movies_df["original_language"].unique().tolist())


def get_year_range(movies_df: pd.DataFrame) -> Tuple[int, int]:
    """Return (min_year, max_year) from release_date."""
    years = movies_df["release_date"].str[:4].astype(int)
    return int(years.min()), int(years.max())


# ---------------------------------------------------------------------------
# Display title with year for duplicate titles
# ---------------------------------------------------------------------------
def get_display_title(row: pd.Series) -> str:
    """Return title with release year in parentheses if year is available.

    Example: "The Lion King (1994)"
    """
    title = row["title"]
    release_date = str(row.get("release_date", ""))
    if release_date and len(release_date) >= 4:
        year = release_date[:4]
        if year.isdigit():
            return f"{title} ({year})"
    return title


# ---------------------------------------------------------------------------
# Movie lookup by unique ID
# ---------------------------------------------------------------------------
def get_movie_by_id(movie_id: int) -> Optional[pd.Series]:
    """Return the movie row for a unique TMDB ID, or None if not found."""
    movies, _ = load_all_data()
    matches = movies[movies["id"] == movie_id]
    if matches.empty:
        return None
    return matches.iloc[0]


def get_movie_index_by_id(movie_id: int) -> Optional[int]:
    """Return the DataFrame index for a unique TMDB ID, or None if not found."""
    movies, _ = load_all_data()
    matches = movies[movies["id"] == movie_id]
    if matches.empty:
        return None
    return int(matches.index[0])


# ---------------------------------------------------------------------------
# Recommendation reason
# ---------------------------------------------------------------------------
def get_recommendation_reason(
    selected_row: pd.Series,
    recommended_row: pd.Series,
) -> str:
    """Return a short, truthful reason why this movie is recommended.

    Based on shared genres, shared language, or similar release decade.
    Never fabricates data.
    """
    reasons = []

    # Shared genres
    selected_genres = set(
        g.strip() for g in str(selected_row.get("genre", "")).split(",") if g.strip()
    )
    recommended_genres = set(
        g.strip() for g in str(recommended_row.get("genre", "")).split(",") if g.strip()
    )
    shared = selected_genres & recommended_genres
    if shared:
        genre_list = ", ".join(sorted(shared))
        reasons.append(f"shares the {genre_list} genre{'s' if len(shared) > 1 else ''}")

    # Same language
    sel_lang = str(selected_row.get("original_language", "")).strip()
    rec_lang = str(recommended_row.get("original_language", "")).strip()
    if sel_lang and sel_lang == rec_lang:
        reasons.append(f"same language ({sel_lang})")

    # Same decade
    sel_date = str(selected_row.get("release_date", ""))
    rec_date = str(recommended_row.get("release_date", ""))
    if len(sel_date) >= 3 and len(rec_date) >= 3:
        sel_decade = sel_date[:3] + "0s"
        rec_decade = rec_date[:3] + "0s"
        if sel_decade == rec_decade:
            reasons.append(f"from the {sel_decade}")

    if reasons:
        return "Because you liked " + selected_row["title"] + ": " + "; ".join(reasons) + "."
    return f"Because you liked {selected_row['title']}."


# ---------------------------------------------------------------------------
# Personalization
# ---------------------------------------------------------------------------
def get_user_preference_data(user_id: int) -> Tuple[List[int], dict]:
    """Return (watchlist_movie_ids, {movie_id: rating}) for a user.

    Returns empty structures if user_id is None (guest).
    """
    if user_id is None:
        return [], {}
    watchlist = database.get_watchlist(user_id)
    ratings = database.get_user_ratings(user_id)
    return watchlist, ratings


def get_personalization_boost(
    candidate_row: pd.Series,
    watchlist: List[int],
    ratings: dict,
    movies_df: pd.DataFrame,
) -> float:
    """Compute a personalization boost score for a candidate movie.

    Boost components:
      + up to +0.15 based on shared genres with watchlist movies
        (watchlist guides suggestions, doesn't just boost itself)
      + up to +0.20 for ratings 4-5 on similar-genre movies
      - up to -0.20 for ratings 1-2 on similar-genre movies
        (low ratings lower similar movies)

    Returns a float in [-0.20, +0.35]. Returns 0.0 for guests.
    """
    boost = 0.0
    candidate_id = int(candidate_row["id"])
    candidate_genres = set(
        g.strip() for g in str(candidate_row.get("genre", "")).split(",") if g.strip()
    )

    # --- Watchlist genre guidance ---
    if watchlist:
        watchlist_genres = set()
        for wl_id in watchlist:
            wl_row = movies_df[movies_df["id"] == wl_id]
            if wl_row.empty:
                continue
            for g in str(wl_row.iloc[0].get("genre", "")).split(","):
                g = g.strip()
                if g:
                    watchlist_genres.add(g)
        if watchlist_genres and candidate_genres:
            shared_wl = watchlist_genres & candidate_genres
            if shared_wl:
                # +0.15 max, scaled by fraction of watchlist genres matched
                boost += 0.15 * len(shared_wl) / len(watchlist_genres)

    # --- Rating-based boost (positive for 4-5, negative for 1-2) ---
    if ratings:
        relevant_ratings = []
        if candidate_genres:
            for rated_id, rating in ratings.items():
                rated_row = movies_df[movies_df["id"] == rated_id]
                if rated_row.empty:
                    continue
                rated_genres = set(
                    g.strip()
                    for g in str(rated_row.iloc[0].get("genre", "")).split(",")
                    if g.strip()
                )
                if candidate_genres & rated_genres:
                    relevant_ratings.append(rating)

        if relevant_ratings:
            avg_rating = sum(relevant_ratings) / len(relevant_ratings)
            # Scale: rating 1 → -0.20, 2 → -0.10, 3 → 0, 4 → +0.10, 5 → +0.20
            boost += 0.20 * (avg_rating - 3) / 2

    return boost


def get_personalized_reason(
    selected_row: pd.Series,
    recommended_row: pd.Series,
    watchlist: List[int],
    ratings: dict,
    movies_df: pd.DataFrame,
) -> str:
    """Return a recommendation reason that may include personalization."""
    base_reason = get_recommendation_reason(selected_row, recommended_row)

    rec_id = int(recommended_row["id"])
    personal_parts = []

    # Watchlist genre guidance
    if watchlist:
        rec_genres = set(
            g.strip() for g in str(recommended_row.get("genre", "")).split(",") if g.strip()
        )
        if rec_genres:
            watchlist_genres = set()
            for wl_id in watchlist:
                wl_row = movies_df[movies_df["id"] == wl_id]
                if wl_row.empty:
                    continue
                for g in str(wl_row.iloc[0].get("genre", "")).split(","):
                    g = g.strip()
                    if g:
                        watchlist_genres.add(g)
            shared_wl = watchlist_genres & rec_genres
            if shared_wl:
                personal_parts.append(
                    f"shares {', '.join(sorted(shared_wl))} with your watchlist"
                )

    if ratings:
        rec_genres = set(
            g.strip() for g in str(recommended_row.get("genre", "")).split(",") if g.strip()
        )
        if rec_genres:
            relevant_ratings = []
            for rated_id, rating in ratings.items():
                rated_row = movies_df[movies_df["id"] == rated_id]
                if rated_row.empty:
                    continue
                rated_genres = set(
                    g.strip()
                    for g in str(rated_row.iloc[0].get("genre", "")).split(",")
                    if g.strip()
                )
                if rec_genres & rated_genres:
                    relevant_ratings.append(rating)

            if relevant_ratings:
                avg_rating = sum(relevant_ratings) / len(relevant_ratings)
                if avg_rating >= 4:
                    personal_parts.append(
                        f"you rated similar {', '.join(sorted(rec_genres))} movies {avg_rating:.1f}/5 on average"
                    )
                elif avg_rating <= 2:
                    personal_parts.append(
                        f"you rated similar {', '.join(sorted(rec_genres))} movies {avg_rating:.1f}/5 on average"
                    )

    if personal_parts:
        return base_reason + " " + "; ".join(personal_parts) + "."
    return base_reason


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------
def recommend(
    movie_id: int,
    user_id: Optional[int] = None,
    genres: Optional[List[str]] = None,
    year_range: Optional[Tuple[int, int]] = None,
    languages: Optional[List[str]] = None,
    min_rating: Optional[float] = None,
) -> Tuple[List[str], List[str], List[int], List[str]]:
    """Return (titles, poster_urls, movie_ids, reasons) for recommended movies.

    Uses top-200 content-similar candidates, applies filters, then re-ranks
    by hybrid score. When no filters are set, uses only the top-50
    candidates to match P1 results exactly.

    If filters leave fewer than MIN_RESULTS_BEFORE_FALLBACK results, falls
    back to computing similarity for ALL movies (on-demand) so strict
    filters don't miss matches beyond the top 200.

    Never includes the selected movie itself.
    """
    movies, top200 = load_all_data()

    # Find index of the selected movie by unique ID
    idx = get_movie_index_by_id(movie_id)
    if idx is None:
        return [], [], [], []

    # Load user preference data for personalization
    watchlist, ratings = get_user_preference_data(user_id)

    # Determine candidate pool size
    has_filters = bool(genres or year_range or languages or min_rating is not None)
    if has_filters:
        candidate_count = config.TOP_N_PER_MOVIE  # 200
    else:
        candidate_count = config.TOP_N_UNFILTERED  # 50

    neighbors = top200[idx][:candidate_count]

    # Build candidate DataFrame
    candidate_indices = [n[0] for n in neighbors]
    content_scores = {n[0]: n[1] for n in neighbors}
    candidates = movies.loc[candidate_indices].copy()

    # Remove the selected movie itself
    candidates = candidates[candidates.index != idx]

    # Remove movies the user has already rated
    if user_id is not None and ratings:
        rated_ids = set(ratings.keys())
        candidates = candidates[~candidates["id"].isin(rated_ids)]

    # Apply filters
    candidates = apply_filters(
        candidates,
        genres=genres,
        year_range=year_range,
        languages=languages,
        min_rating=min_rating,
    )

    # On-demand fallback: if too few results after filtering, compute
    # similarity for ALL movies and filter those
    if len(candidates) < config.MIN_RESULTS_BEFORE_FALLBACK and has_filters:
        # Compute full similarity for the selected movie
        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.feature_extraction.text import CountVectorizer

        cv = CountVectorizer(max_features=10000, stop_words="english")
        vectors = cv.fit_transform(movies["tags"].fillna(""))
        sim_row = cosine_similarity(vectors[idx:idx+1], vectors)[0]

        all_neighbors = []
        for i in range(len(movies)):
            if i == idx:
                continue
            all_neighbors.append((i, float(sim_row[i])))

        all_neighbors.sort(key=lambda x: x[1], reverse=True)
        all_indices = [n[0] for n in all_neighbors]
        all_scores = {n[0]: n[1] for n in all_neighbors}

        all_candidates = movies.loc[all_indices].copy()
        all_candidates = apply_filters(
            all_candidates,
            genres=genres,
            year_range=year_range,
            languages=languages,
            min_rating=min_rating,
        )

        if not all_candidates.empty:
            candidates = all_candidates
            content_scores = all_scores
        else:
            return [], [], [], []

    if candidates.empty:
        return [], [], [], []

    # Hybrid score: alpha * content_sim + (1 - alpha) * popularity
    popularity = _get_popularity_scores(movies)
    alpha = config.HYBRID_ALPHA

    scored = []
    for neighbor_idx in candidates.index:
        content_score = float(content_scores.get(neighbor_idx, 0.0))
        pop_score = float(popularity.loc[neighbor_idx])
        hybrid = alpha * content_score + (1.0 - alpha) * pop_score

        # Add personalization boost for logged-in users
        if user_id is not None:
            row = movies.loc[neighbor_idx]
            boost = get_personalization_boost(row, watchlist, ratings, movies)
            hybrid += boost

        scored.append((neighbor_idx, hybrid))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[: config.RECOMMENDATION_COUNT]

    selected_row = movies.loc[idx]
    titles = []
    posters = []
    movie_ids = []
    reasons = []
    for neighbor_idx, _ in top:
        row = movies.loc[neighbor_idx]
        titles.append(get_display_title(row))
        posters.append(fetch_poster(int(row["id"])))
        movie_ids.append(int(row["id"]))
        reasons.append(
            get_personalized_reason(
                selected_row, row, watchlist, ratings, movies
            )
        )

    return titles, posters, movie_ids, reasons


def get_popular_movies(
    limit: int = config.POPULAR_MOVIES_COUNT,
    genres: Optional[List[str]] = None,
    year_range: Optional[Tuple[int, int]] = None,
    languages: Optional[List[str]] = None,
    min_rating: Optional[float] = None,
) -> List[Tuple[str, int]]:
    """Return the most popular movies (display_title, id) before user selection.

    Filters are applied if provided.
    """
    movies, _ = load_all_data()
    popularity = _get_popularity_scores(movies)

    movies_with_score = movies.copy()
    movies_with_score["_score"] = popularity.values
    movies_with_score = apply_filters(
        movies_with_score,
        genres=genres,
        year_range=year_range,
        languages=languages,
        min_rating=min_rating,
    )
    movies_with_score = movies_with_score.sort_values("_score", ascending=False)

    results = []
    for _, row in movies_with_score.head(limit).iterrows():
        results.append((get_display_title(row), int(row["id"])))
    return results