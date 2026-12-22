# PHASE 2: REDEVELOPMENT PLAN

## Priority-Ranked Feature Roadmap

### P0 — Critical Fixes (Must fix before anything else)
| # | Feature | Effort | Files Affected | Description |
|---|---|---|---|---|
| P0-1 | Fix missing `similarity.pkl` | 1 hr | `app.py` | Recompute and save the cosine similarity matrix from the tags using CountVectorizer. Without this, the app crashes on startup. |
| P0-2 | Fix `fetch_poster()` API key | 30 min | `app.py` | Replace hardcoded `your_api_key` with proper TMDB API key from `.env`. Add error handling for failed requests. |
| P0-3 | Add `.env` support for secrets | 30 min | `app.py`, `.env` | Move API configuration to `.env` file. Use `os.getenv()` to read values. Never hardcode keys. |

### P1 — Core Recommendation Improvements
| # | Feature | Effort | Files Affected | Description |
|---|---|---|---|---|
| P1-1 | Hybrid recommendation (content + collaborative-inspired) | 2 hrs | `app.py` | Enhance the recommendation engine to use a hybrid approach. When similarity scores are low, fall back to popular movies. This helps with new users who have no history. |
| P1-2 | Handle new users (no history) | 1 hr | `app.py` | Default to top-popular movies when no user history exists. Add a "New User" mode that shows trending/popular movies. |
| P1-3 | Caching with `st.cache_resource` / `st.cache_data` | 30 min | `app.py` | Cache the CountVectorizer, similarity matrix, and movie DataFrame to avoid recomputation on every run. |

### P2 — Search & Filters
| # | Feature | Effort | Files Affected | Description |
|---|---|---|---|---|
| P2-1 | Autocomplete/search in movie selector | 1 hr | `app.py` | Replace the bare `st.selectbox` with `st.search_input` or a filtered selectbox that types-ahead matches movie titles. |
| P2-2 | Genre filter | 1 hr | `app.py` | Add a multi-select checkbox for genres. Filter recommendations by selected genres. |
| P2-3 | Year/Release date filter | 30 min | `app.py` | Add a slider or date range picker to filter by release year. |
| P2-4 | Language filter | 30 min | `app.py` | Add a dropdown for `original_language`. |
| P2-5 | Minimum rating filter | 30 min | `app.py` | Add a slider for `vote_average` (minimum rating). |

### P3 — Movie Detail Page
| # | Feature | Effort | Files Affected | Description |
|---|---|---|---|---|
| P3-1 | Movie detail page with poster, cast, trailer, similar movies | 3 hrs | `app.py` (or new `detail.py`) | When a movie is clicked, show a dedicated page with: poster (from TMDB), basic info, overview, similar movies (from recommendation engine), and YouTube trailer key (from TMDB). |

### P4 — User Accounts & Watchlist
| # | Feature | Effort | Files Affected | Description |
|---|---|---|---|---|
| P4-1 | Login/Logout system | 2 hrs | `app.py` | Add simple session-based login (username/password stored in `.env` or use Streamlit's `st.session_state`). |
| P4-2 | Watchlist per user | 2 hrs | `app.py` | Allow logged-in users to add/remove movies from a personal watchlist. Persist using a simple SQLite or append to a user-specific file. |
| P4-3 | Rate movies | 1 hr | `app.py` | Let users rate movies on a scale. Store ratings and use them to improve future recommendations. |
| P4-4 | View watch history | 1 hr | `app.py` | Display a user's watched movies and ratings. |

### P5 — UI/UX Enhancements
| # | Feature | Effort | Files Affected | Description |
|---|---|---|---|---|
| P5-1 | Loading, empty, and error states | 1 hr | `app.py` | Add `st.spinner`, `st.empty` messages, and try/except error boundaries. |
| P5-2 | Responsive layout | 1 hr | `app.py` | Use `st.columns` dynamically, `st.expander` for details, and ensure mobile-friendliness. |
| P5-3 | No results state | 30 min | `app.py` | Show a friendly message when no movies match the filter criteria. |
| P5-4 | Improve dropdown UX | 30 min | `app.py` | Add search/autocomplete, limit visible items, show "type to filter" hint. |

---

## Summary of Files Affected
All changes stay within `app.py` (the single Streamlit file). No new files are needed for the MVP. The `.env` file will be created for secret management.

## Before-and-After Summary
| Area | Before (Current) | After (Planned) |
|---|---|---|
| **Recommendations** | Content-based only, 5 movies, similarity.pkl missing | Hybrid fallback, new-user handling, cached |
| **Posters** | Broken (hardcoded API key) | Working (from `.env` TMDB key) |
| **Search** | Plain dropdown of 10K titles | Autocomplete/filtered selectbox |
| **Filters** | None | Genre, year, language, rating |
| **User Features** | None | Login, watchlist, ratings, history |
| **Detail Page** | None | Poster, overview, similar movies, trailer |
| **UI States** | None | Loading, empty, error states |
| **Security** | API key in code | Secrets in `.env` |

---