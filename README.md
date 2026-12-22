# Movie Recommendation System

A simple Streamlit-based movie recommendation system that suggests movies
similar to a user-selected title using content-based filtering with a
hybrid popularity boost, plus user accounts, watchlist, ratings, and
watch history.

## Tech Stack

- **Frontend/UI:** Streamlit
- **Data:** `movies.csv` (10,000 movies with id, title, genre, original_language,
  overview, release_date, vote_average, vote_count, etc.)
- **Recommendation:** CountVectorizer + cosine similarity on `tags`
  (overview + genre), stored as top-200 similar movies per title; re-ranked
  with an IMDB-style weighted rating (content similarity + popularity)
  + personalization from user ratings and watchlist
- **Posters, cast, trailers:** TMDB API (api.themoviedb.org, image.tmdb.org)
- **Database:** SQLite (`movie_recommender.db`) — users, watchlist,
  ratings, watch history
- **Dependencies:** streamlit, pandas, scikit-learn, numpy, python-dotenv,
  requests, bcrypt

## Setup

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd movie_recemmondation_system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment**
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Get a free TMDB API key at https://www.themoviedb.org/settings/api
   - Paste it into `.env`:
     ```
     TMDB_API_KEY=your_actual_api_key
     ```

4. **Generate the data files** (required before running the app)
   ```bash
   python build_similarity.py
   ```
   This reads `movies.csv` and writes `movies_list.pkl` and
   `similarity_top200.pkl`. A fresh clone only needs `movies.csv`.

5. **Run the app**
   ```bash
   streamlit run app.py
   ```

6. **Run tests**
   ```bash
   python3 -m unittest tests.test_recommender -v
   ```

## Features (Phase 0 through Phase 5)

- **Browse as guest** — no account required to view popular movies and get
  recommendations
- **Sign up / Log in / Log out** — bcrypt-hashed passwords, SQLite storage
- **Searchable dropdown** of 10,000 titles
- **Click "Show recommend"** to get 5 similar movies with posters
- **Popular movies shown before selection** (landing page)
- **Hybrid recommendations**: content similarity + IMDB-style weighted rating
- **Filters** (sidebar): genre, release year range, language, minimum rating
  + Reset button
- Filters apply to both popular movies and recommendations
- **Movie detail view**: poster, title, year, genres, language, rating,
  overview, cast, and YouTube trailer link
- **Similar movies in detail view**: each opens its own detail view with
  back navigation
- **"Because you liked..." reason**: truthful reason based on shared genres,
  language, release decade, watchlist, and your past ratings
- **Watchlist**: add or remove movies (by TMDB ID, not title)
- **Ratings**: rate movies 1–5; your ratings influence future recommendations
- **Watch history**: a movie is counted as viewed when its detail page
  opens (no duplicates on Streamlit reruns)
- **Personalized recommendations**: logged-in users get boosted scores for
  movies on their watchlist or similar to movies they've rated highly.
  New users and guests get the same popular and content-based results.
- **Top-200 similarity storage**: 133× smaller than full matrix (22.9 MB vs 763 MB).
  On-demand similarity fallback ensures strict filters never miss matches
  beyond the top 200.
- **Duplicate titles handled by unique TMDB ID** (e.g., "12 Angry Men (1957)"
  vs "12 Angry Men (1997)" are distinct selections)
- **Responsive UI**: mobile-friendly layout with equal poster sizes and
  truncated long titles
- **Loading, empty, error, and success states** throughout the app
- Posters fetched from TMDB (with placeholder fallback on failure)
- Data loading, poster, cast, and trailer requests cached; requests use a
  10-second timeout
- API key kept in `.env` (never committed)
- Fixed: missing `similarity.pkl`, broken poster fetch, hardcoded API key,
  misspelled `recommand` → `recommend`

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI (landing + detail views, session state navigation, auth integration, responsive CSS) |
| `config.py` | Paths, constants, `.env` loading, TMDB endpoints |
| `recommender.py` | Recommendation logic, filtering, TMDB fetching, caching, reasons, personalization |
| `auth.py` | Signup, login, logout with bcrypt password hashing |
| `database.py` | SQLite — users, watchlist, ratings, watch history tables |
| `build_similarity.py` | Generates `movies_list.pkl` and `similarity_top200.pkl` from `movies.csv` |
| `tests/test_recommender.py` | Unit tests (58 tests): filters, empty results, duplicate titles, TMDB mocking, reasons, on-demand fallback, auth, rated-movie exclusion, low-rating penalty |
| `tests/test_apptest.py` | AppTest UI flow tests (7 tests): signup, login, wrong password, duplicate username, guest browse, filters, logout |
| `tests/__init__.py` | Test package marker |
| `movies.csv` | Source dataset (10,000 movies) |
| `movies_list.pkl` | Pickled DataFrame (id, title, genre, original_language, tags, release_date, vote_average, vote_count) — generated |
| `similarity_top200.pkl` | Top-200 similar movies per title — generated, gitignored |
| `movie_recommender.db` | SQLite user data — generated, gitignored |
| `.env` | TMDB API key (local, gitignored) |
| `.env.example` | Template for `.env` |
| `.gitignore` | Ignores `.env`, `*.pkl`, `*.db`, caches, OS files |
| `requirements.txt` | Python dependencies |

## Recommendation Logic

1. `tags = overview + genre` for each movie
2. `CountVectorizer(max_features=10000, stop_words='english')` converts tags to a sparse matrix
3. `cosine_similarity` computes pairwise similarity between all movies
4. Only the top-200 most similar movies per title are stored (sparse storage)
5. At recommendation time:
   - Without filters: use top-50 candidates (matches Phase 1 exactly)
   - With filters: use top-200 candidates, apply filters, then re-rank
   - With strict filters yielding <5 results: on-demand similarity computed
     for ALL movies, then filtered
6. Candidates are re-ranked using a hybrid score:
   `hybrid = alpha * content_similarity + (1 - alpha) * normalized_popularity`
   where `alpha = 0.7` and popularity is an IMDB-style weighted rating
   based on `vote_average` and `vote_count` from `movies.csv`
7. **Personalization** (logged-in users only): a boost is added for movies
   sharing genres with your watchlist (up to +0.15) and for movies sharing
   genres with your highly-rated movies (up to +0.20 for 5-star, down to
   -0.20 for 1-star). Guests and new users get the same results as before
   personalization.
8. Already-rated movies are excluded from recommendations.
9. The selected movie is never included in its own results
10. Selection and recommendations are done by unique TMDB ID, not title
11. Posters, cast, and trailers are fetched from TMDB using the movie's ID

## "Because you liked..." Reason

Each recommendation includes a short, truthful reason based on real data:
- Shared genres (e.g., "shares the Drama, Crime genres")
- Same original language
- Same release decade
- Personalization: "it's on your watchlist" or "you rated similar X movies Y/5 on average"

If no shared data is found, the reason simply states the selected movie title.

## Limitations

- SQLite data may be lost on some free hosting platforms (the `.db` file
  is gitignored and not deployed automatically)
- No password reset or email verification
- No handling for new users without history beyond popular-movies fallback

## License

MIT