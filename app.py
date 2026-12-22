"""Movie Recommender System — Streamlit UI (Phase 5).

Modules:
  - config.py      : paths, constants, .env
  - recommender.py : recommendation logic, filtering, TMDB, caching
  - auth.py        : signup, login, logout (bcrypt)
  - database.py    : SQLite — users, watchlist, ratings, watch history
"""

from typing import Optional

import streamlit as st

import config
import recommender
import auth
import database


# ---------------------------------------------------------------------------
# Page config and CSS
# ---------------------------------------------------------------------------
def set_page_config_and_css() -> None:
    """Configure page layout and inject responsive CSS."""
    st.set_page_config(
        page_title="Movie Recommender",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        /* Mobile-responsive: stack columns on narrow screens */
        @media (max-width: 768px) {
            .movie-card {
                margin-bottom: 1rem;
            }
            .movie-card img {
                width: 100% !important;
                max-width: 200px;
                height: auto;
                display: block;
                margin: 0 auto 0.5rem auto;
            }
            .movie-card-title {
                font-size: 0.9rem;
                text-align: center;
                margin-bottom: 0.25rem;
            }
        }
        /* Desktop: equal poster sizes */
        .movie-card {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.5rem;
            padding: 0.5rem;
        }
        .movie-card img {
            width: 100%;
            max-width: 180px;
            height: 270px;
            object-fit: cover;
            border-radius: 6px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .movie-card-title {
            font-size: 0.85rem;
            text-align: center;
            line-height: 1.2;
            margin: 0;
        }
        .movie-card-caption {
            font-size: 0.75rem;
            color: #666;
            text-align: center;
            line-height: 1.2;
        }
        /* Button styling */
        .stButton > button {
            width: 100%;
            font-size: 0.8rem;
            padding: 0.3rem 0.5rem;
        }
        /* Hide Streamlit default elements */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# App initialization
# ---------------------------------------------------------------------------
def init_app() -> None:
    """Initialize the database and session state."""
    database.init_db()

    defaults = {
        "page": "landing",
        "viewing_movie_id": None,
        "authenticated": False,
        "auth_user_id": None,
        "auth_username": None,
        "viewed_movie_id": None,
        "signup_success": False,
        "login_success": False,
        "auth_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# Auth views
# ---------------------------------------------------------------------------
def render_movie_card(
    display_title: str,
    poster_url: str,
    movie_id: int,
    user_id: Optional[int],
    key_prefix: str = "card",
) -> None:
    """Render a movie card with equal poster size, watchlist toggle, rating, and detail link."""
    with st.container():
        st.image(poster_url, use_container_width=True)
        st.markdown(
            f'<p class="movie-card-title">{display_title}</p>',
            unsafe_allow_html=True,
        )

        # Watchlist toggle
        if user_id is not None:
            in_wl = database.is_in_watchlist(user_id, movie_id)
            wl_label = "✓ Watchlist" if in_wl else "+ Watchlist"
            if st.button(
                wl_label,
                key=f"{key_prefix}_wl_{movie_id}",
                use_container_width=True,
            ):
                if in_wl:
                    database.remove_from_watchlist(user_id, movie_id)
                    st.success("Removed from watchlist.")
                else:
                    database.add_to_watchlist(user_id, movie_id)
                    st.success("Added to watchlist.")
                st.rerun()

        # Rating
        if user_id is not None:
            current_rating = database.get_user_rating(user_id, movie_id)
            rating = st.select_slider(
                "Rate",
                options=[1, 2, 3, 4, 5],
                value=current_rating if current_rating else 3,
                key=f"{key_prefix}_rate_{movie_id}",
                label_visibility="collapsed",
            )
            if st.button(
                "Save rating",
                key=f"{key_prefix}_save_{movie_id}",
                use_container_width=True,
            ):
                database.rate_movie(user_id, movie_id, rating)
                st.success(f"Rated {rating}/5.")
                st.rerun()

        # View details
        if st.button(
            "View details",
            key=f"{key_prefix}_detail_{movie_id}",
            use_container_width=True,
        ):
            st.session_state["viewing_movie_id"] = movie_id
            st.session_state["page"] = "detail"
            st.rerun()


def render_loading_spinner(message: str = "Loading...") -> None:
    """Show a loading spinner with a message."""
    with st.spinner(message):
        st.empty()


def render_empty_state(message: str, icon: str = "📭") -> None:
    """Show a clear empty state."""
    st.info(f"{icon} {message}")


def render_error_state(message: str) -> None:
    """Show a clear error state."""
    st.error(message)


def render_success_state(message: str) -> None:
    """Show a clear success state."""
    st.success(message)


# ---------------------------------------------------------------------------
# Movie detail view
# ---------------------------------------------------------------------------
def render_movie_detail(movie_id: int, user_id: Optional[int]) -> None:
    """Render the full movie detail view."""
    movie_row = recommender.get_movie_by_id(movie_id)
    if movie_row is None:
        render_error_state("Movie not found.")
        if st.button("← Back to home", key="detail_notfound_back"):
            st.session_state["page"] = "landing"
            st.session_state["viewing_movie_id"] = None
            st.rerun()
        return

    release_date = str(movie_row.get("release_date", ""))
    year = release_date[:4] if release_date and len(release_date) >= 4 else "Unknown"

    # Record watch history (dedup per rerun via session state)
    if user_id is not None:
        if st.session_state.get("viewed_movie_id") != movie_id:
            database.add_watch_history(user_id, movie_id)
            st.session_state["viewed_movie_id"] = movie_id

    # Back button
    if st.button("← Back to home", key="detail_back"):
        st.session_state["page"] = "landing"
        st.session_state["viewing_movie_id"] = None
        st.session_state["viewed_movie_id"] = None
        st.rerun()
    st.divider()

    # Movie header
    st.subheader(recommender.get_display_title(movie_row))

    col_poster, col_info = st.columns([1, 2], gap="large")
    with col_poster:
        poster_url = recommender.fetch_poster(movie_id)
        st.image(poster_url, use_container_width=True)
    with col_info:
        st.write(f"**Year:** {year}")
        st.write(f"**Genres:** {movie_row.get('genre', 'Unknown')}")
        st.write(f"**Language:** {movie_row.get('original_language', 'Unknown')}")
        st.write(f"**Rating:** {float(movie_row.get('vote_average', 0))}/10")
        st.write(f"**Overview:** {movie_row.get('overview', 'No overview available.')}")

    # Cast
    cast = recommender.fetch_cast(movie_id)
    if cast:
        st.write(f"**Cast:** {', '.join(cast)}")
    else:
        st.write("*Cast information unavailable.*")

    # Trailer
    trailer_key = recommender.fetch_trailer_key(movie_id)
    if trailer_key:
        st.write(f"▶ **Trailer:** https://www.youtube.com/watch?v={trailer_key}")
    else:
        st.write("*Trailer unavailable.*")

    # Watchlist toggle
    if user_id is not None:
        st.divider()
        in_wl = database.is_in_watchlist(user_id, movie_id)
        wl_label = "✓ On watchlist" if in_wl else "+ Add to watchlist"
        if st.button(
            wl_label, key=f"detail_wl_{movie_id}", use_container_width=True
        ):
            if in_wl:
                database.remove_from_watchlist(user_id, movie_id)
                render_success_state("Removed from watchlist.")
            else:
                database.add_to_watchlist(user_id, movie_id)
                render_success_state("Added to watchlist.")
            st.rerun()

        # Rating
        current_rating = database.get_user_rating(user_id, movie_id)
        st.write("**Your rating:**")
        rating = st.select_slider(
            "Rate this movie",
            options=[1, 2, 3, 4, 5],
            value=current_rating if current_rating else 3,
            key=f"detail_rate_{movie_id}",
        )
        if st.button(
            "Save rating", key=f"detail_save_rate_{movie_id}", use_container_width=True
        ):
            database.rate_movie(user_id, movie_id, rating)
            render_success_state(f"Rated {rating}/5.")
            st.rerun()

    # Similar movies
    st.divider()
    st.subheader("Similar Movies")
    similar_titles, similar_posters, similar_ids, similar_reasons = recommender.recommend(
        movie_id,
        user_id=user_id,
        genres=None,
        year_range=None,
        languages=None,
        min_rating=None,
    )
    if similar_titles:
        cols = st.columns(min(3, len(similar_titles)))
        for col, title, poster, mid, reason in zip(
            cols, similar_titles, similar_posters, similar_ids, similar_reasons
        ):
            with col:
                render_movie_card(title, poster, mid, user_id, key_prefix="similar")
                st.markdown(
                    f'<p class="movie-card-caption">{reason}</p>',
                    unsafe_allow_html=True,
                )
    else:
        render_empty_state("No similar movies found.")


# ---------------------------------------------------------------------------
# User sidebar (authenticated)
# ---------------------------------------------------------------------------
def render_user_sidebar(user_id: int, username: str) -> None:
    """Render the authenticated user's sidebar."""
    with st.sidebar:
        st.success(f"Logged in as {username}")

        if st.button("Log out", key="sidebar_logout", use_container_width=True):
            auth.logout()
            st.session_state["authenticated"] = False
            st.session_state["auth_user_id"] = None
            st.session_state["auth_username"] = None
            st.session_state["page"] = "landing"
            st.session_state["viewing_movie_id"] = None
            st.session_state["viewed_movie_id"] = None
            st.session_state["auth_error"] = None
            st.rerun()

        st.divider()

        # Watchlist
        st.subheader("📋 Watchlist")
        watchlist_ids = database.get_watchlist(user_id)
        if watchlist_ids:
            movies, _ = recommender.load_all_data()
            for mid in watchlist_ids:
                row = movies[movies["id"] == mid]
                if not row.empty:
                    r = row.iloc[0]
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.caption(recommender.get_display_title(r))
                    with col2:
                        if st.button("✕", key=f"sidebar_unwatch_{mid}"):
                            database.remove_from_watchlist(user_id, mid)
                            st.rerun()
        else:
            render_empty_state("Your watchlist is empty.", icon="📭")

        st.divider()

        # Ratings
        st.subheader("⭐ Your Ratings")
        user_ratings = database.get_user_ratings(user_id)
        if user_ratings:
            movies, _ = recommender.load_all_data()
            for mid, rating in user_ratings.items():
                row = movies[movies["id"] == mid]
                if not row.empty:
                    r = row.iloc[0]
                    st.caption(f"{recommender.get_display_title(r)}: {rating}/5")
        else:
            render_empty_state("You haven't rated any movies yet.", icon="⭐")

        st.divider()

        # Watch history
        st.subheader("🕒 Watch History")
        history_ids = database.get_watch_history(user_id)
        if history_ids:
            movies, _ = recommender.load_all_data()
            for mid in history_ids[:10]:
                row = movies[movies["id"] == mid]
                if not row.empty:
                    r = row.iloc[0]
                    st.caption(recommender.get_display_title(r))
        else:
            render_empty_state("You haven't viewed any movies yet.", icon="🕒")


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main() -> None:
    set_page_config_and_css()
    init_app()

    user_id = auth.require_auth()

    # ---- Landing page (visible to everyone, guests and logged-in) ----
    try:
        movies, _ = recommender.load_all_data()
    except FileNotFoundError as exc:
        render_error_state(str(exc))
        st.info("Run `python build_similarity.py` to generate the required data files.")
        st.stop()

    st.title("🎬 Movie Recommender")

    # Build display titles and ID mapping
    display_titles = [
        recommender.get_display_title(row) for _, row in movies.iterrows()
    ]
    title_to_id = {}
    for _, row in movies.iterrows():
        title_to_id[recommender.get_display_title(row)] = int(row["id"])

    # ---- Sidebar: auth forms (guest) or user options (logged-in) ----
    with st.sidebar:
        if not st.session_state["authenticated"]:
            st.header("🔐 Sign in or Sign up")
            render_auth_view_sidebar()
        else:
            render_user_sidebar(user_id, st.session_state["auth_username"])
            st.divider()

        st.divider()
        st.header("🔍 Filters")

        all_genres = recommender.get_available_genres(movies)
        selected_genres = st.multiselect(
            "Genre", all_genres, default=[], key="sidebar_genre"
        )

        min_year, max_year = recommender.get_year_range(movies)
        year_range = st.slider(
            "Release year",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year),
            key="sidebar_year",
        )

        all_languages = recommender.get_available_languages(movies)
        selected_languages = st.multiselect(
            "Language", all_languages, default=[], key="sidebar_language"
        )

        min_rating = st.slider(
            "Minimum rating",
            min_value=0.0,
            max_value=10.0,
            value=0.0,
            step=0.1,
            key="sidebar_min_rating",
        )

        if st.button(
            "Reset filters",
            key="landing_reset_filters",
            use_container_width=True,
        ):
            st.session_state.pop("selected_genres", None)
            st.session_state.pop("selected_languages", None)
            st.session_state.pop("year_range", None)
            st.session_state.pop("min_rating", None)
            st.rerun()

    genres = selected_genres if selected_genres else None
    year_range_tuple = year_range if year_range != (min_year, max_year) else None
    languages = selected_languages if selected_languages else None
    min_rating_value = min_rating if min_rating > 0.0 else None

    # ---- Popular movies section ----
    st.subheader("🔥 Popular Movies")
    popular = recommender.get_popular_movies(
        limit=config.POPULAR_MOVIES_COUNT,
        genres=genres,
        year_range=year_range_tuple,
        languages=languages,
        min_rating=min_rating_value,
    )
    if popular:
        cols = st.columns(min(4, len(popular)))
        for col, (title, movie_id) in zip(cols, popular):
            with col:
                render_movie_card(
                    title,
                    recommender.fetch_poster(movie_id),
                    movie_id,
                    user_id,
                    key_prefix="pop",
                )
    else:
        render_empty_state(
            "No popular movies match the selected filters.", icon="🔥"
        )
    st.divider()

    # ---- Movie selector ----
    st.subheader("🎯 Find similar movies")
    selectvalue = st.selectbox(
        "Select movie from dropdown", display_titles, key="landing_movie_select"
    )
    selected_id = title_to_id[selectvalue]

    if st.button(
        "Show recommendations",
        key="landing_show_recs",
        use_container_width=True,
    ):
        with st.spinner("Finding similar movies..."):
            movie_name, movie_poster, movie_ids, reasons = recommender.recommend(
                selected_id,
                user_id=user_id,
                genres=genres,
                year_range=year_range_tuple,
                languages=languages,
                min_rating=min_rating_value,
            )

        if not movie_name:
            render_empty_state(
                "No recommendations found for this movie with the selected filters.",
                icon="🎯",
            )
        else:
            st.subheader(f"Because you liked {selectvalue}:")
            cols = st.columns(len(movie_name))
            for col, name, poster, mid, reason in zip(
                cols, movie_name, movie_poster, movie_ids, reasons
            ):
                with col:
                    render_movie_card(name, poster, mid, user_id, key_prefix="rec")
                    st.markdown(
                        f'<p class="movie-card-caption">{reason}</p>',
                        unsafe_allow_html=True,
                    )

    # ---- Detail page ----
    if st.session_state["page"] == "detail" and st.session_state["viewing_movie_id"]:
        render_movie_detail(
            st.session_state["viewing_movie_id"],
            user_id,
        )


def render_auth_view_sidebar() -> None:
    """Render compact signup/login forms in the sidebar."""
    st.subheader("Create an account")
    with st.form("sidebar_signup_form", clear_on_submit=True):
        new_username = st.text_input(
            "Username", key="sidebar_signup_username",
            placeholder="3–30 characters",
        )
        new_password = st.text_input(
            "Password", key="sidebar_signup_password",
            type="password", placeholder="6+ characters",
        )
        submit = st.form_submit_button(
            "Create account", key="sidebar_signup_submit", use_container_width=True
        )
        if submit:
            ok, msg = auth.signup(new_username, new_password)
            if ok:
                st.session_state["signup_success"] = True
                st.session_state["auth_error"] = None
                st.rerun()
            else:
                st.session_state["auth_error"] = msg
                st.rerun()

    st.subheader("Log in")
    with st.form("sidebar_login_form", clear_on_submit=True):
        login_username = st.text_input("Username", key="sidebar_login_username")
        login_password = st.text_input(
            "Password", key="sidebar_login_password", type="password"
        )
        submit = st.form_submit_button(
            "Log in", key="sidebar_login_submit", use_container_width=True
        )
        if submit:
            ok, msg, user_id = auth.login(login_username, login_password)
            if ok:
                st.session_state["authenticated"] = True
                st.session_state["auth_user_id"] = user_id
                st.session_state["auth_username"] = login_username
                st.session_state["auth_error"] = None
                st.rerun()
            else:
                st.session_state["auth_error"] = msg
                st.rerun()

    if st.session_state["signup_success"]:
        st.success("Account created successfully. Please log in.")
        st.session_state["signup_success"] = False

    if st.session_state["auth_error"]:
        st.error(st.session_state["auth_error"])

    st.info("Browse as a guest, or log in to save your watchlist, ratings, and history.")


if __name__ == "__main__":
    main()