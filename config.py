"""Configuration: paths, constants, and environment variables."""

import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- File paths (relative to this file) ---
MOVIES_CSV = os.path.join(BASE_DIR, "movies.csv")
MOVIES_PKL = os.path.join(BASE_DIR, "movies_list.pkl")
SIMILARITY_PKL = os.path.join(BASE_DIR, "similarity_top200.pkl")

# --- TMDB ---
load_dotenv(os.path.join(BASE_DIR, ".env"))
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_POSTER = (
    "https://via.placeholder.com/500x750/cccccc/666666"
    "?text=No+Poster+Available"
)

TMDB_CREDITS_ENDPOINT = "/movie/{movie_id}/credits"
TMDB_VIDEOS_ENDPOINT = "/movie/{movie_id}/videos"

# --- Recommendation constants ---
TOP_N_PER_MOVIE = 200           # stored top-200 similar movies per title
TOP_N_UNFILTERED = 50           # used when no filters (matches P1 exactly)
TOP_N_ON_DEMAND = None          # None = compute similarity for ALL movies
RECOMMENDATION_COUNT = 5        # how many to show to the user
HYBRID_ALPHA = 0.7              # weight for content similarity vs popularity
POPULAR_MOVIES_COUNT = 12       # how many popular movies to show on landing
MIN_RESULTS_BEFORE_FALLBACK = 5  # if fewer than this after filtering, go on-demand

# --- Caching ---
POSTER_CACHE_TTL_SECONDS = 3600  # 1 hour
REQUEST_TIMEOUT_SECONDS = 10
TMDB_CACHE_TTL_SECONDS = 3600    # 1 hour