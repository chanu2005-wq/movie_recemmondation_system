"""SQLite database layer for user accounts, watchlist, ratings, and watch history."""

import os
import sqlite3
from typing import List, Optional, Tuple

import config

DB_PATH = os.path.join(config.BASE_DIR, "movie_recommender.db")


def _resolve_db_path(db_path: Optional[str]) -> str:
    """Return the database path, falling back to the module default."""
    return db_path if db_path is not None else DB_PATH


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a connection to the SQLite database.

    Uses check_same_thread=False so Streamlit can use it across reruns.
    """
    db_path = _resolve_db_path(db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create tables if they don't exist."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id),
                UNIQUE(user_id, movie_id)
            );

            CREATE TABLE IF NOT EXISTS ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, movie_id)
            );

            CREATE TABLE IF NOT EXISTS watch_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                viewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# User operations
# ---------------------------------------------------------------------------
def create_user(
    username: str, password_hash: str, db_path: Optional[str] = None
) -> bool:
    """Create a new user. Returns True on success, False if username exists."""
    if not username or not username.strip():
        return False
    username = username.strip()
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, password_hash),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_user_by_username(
    username: str, db_path: Optional[str] = None
) -> Optional[dict]:
    """Return a user row by username, or None if not found."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "SELECT id, username, password_hash, created_at FROM users WHERE username = ?",
            (username,),
        )
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_user_by_id(user_id: int, db_path: Optional[str] = None) -> Optional[dict]:
    """Return a user row by id, or None if not found."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "SELECT id, username, password_hash, created_at FROM users WHERE id = ?",
            (user_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Watchlist operations
# ---------------------------------------------------------------------------
def add_to_watchlist(
    user_id: int, movie_id: int, db_path: Optional[str] = None
) -> bool:
    """Add a movie to the user's watchlist. Returns True if added, False if already present."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO watchlist (user_id, movie_id) VALUES (?, ?)",
            (user_id, movie_id),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def remove_from_watchlist(
    user_id: int, movie_id: int, db_path: Optional[str] = None
) -> bool:
    """Remove a movie from the user's watchlist. Returns True if removed."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "DELETE FROM watchlist WHERE user_id = ? AND movie_id = ?",
            (user_id, movie_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def is_in_watchlist(
    user_id: int, movie_id: int, db_path: Optional[str] = None
) -> bool:
    """Check if a movie is in the user's watchlist."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "SELECT 1 FROM watchlist WHERE user_id = ? AND movie_id = ?",
            (user_id, movie_id),
        )
        return cur.fetchone() is not None
    finally:
        conn.close()


def get_watchlist(user_id: int, db_path: Optional[str] = None) -> List[int]:
    """Return a list of movie IDs in the user's watchlist."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "SELECT movie_id FROM watchlist WHERE user_id = ? ORDER BY added_at DESC",
            (user_id,),
        )
        return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Rating operations
# ---------------------------------------------------------------------------
def rate_movie(
    user_id: int, movie_id: int, rating: int, db_path: Optional[str] = None
) -> bool:
    """Rate a movie (1-5). Returns True on success."""
    if not isinstance(rating, int) or rating < 1 or rating > 5:
        return False
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO ratings (user_id, movie_id, rating) VALUES (?, ?, ?)
            ON CONFLICT(user_id, movie_id) DO UPDATE SET rating = excluded.rating,
                created_at = CURRENT_TIMESTAMP
            """,
            (user_id, movie_id, rating),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def get_user_rating(
    user_id: int, movie_id: int, db_path: Optional[str] = None
) -> Optional[int]:
    """Return the user's rating for a movie, or None if not rated."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "SELECT rating FROM ratings WHERE user_id = ? AND movie_id = ?",
            (user_id, movie_id),
        )
        row = cur.fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def get_user_ratings(user_id: int, db_path: Optional[str] = None) -> dict:
    """Return a dict of {movie_id: rating} for the user."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "SELECT movie_id, rating FROM ratings WHERE user_id = ?",
            (user_id,),
        )
        return {row[0]: row[1] for row in cur.fetchall()}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Watch history operations
# ---------------------------------------------------------------------------
def add_watch_history(
    user_id: int, movie_id: int, db_path: Optional[str] = None
) -> None:
    """Record that a user viewed a movie's detail page.

    Does not enforce uniqueness; the caller is responsible for avoiding
    duplicates on Streamlit reruns (via session state).
    """
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO watch_history (user_id, movie_id) VALUES (?, ?)",
            (user_id, movie_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_watch_history(user_id: int, db_path: Optional[str] = None) -> List[int]:
    """Return a list of movie IDs the user has viewed, most recent first."""
    db_path = _resolve_db_path(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            SELECT movie_id FROM watch_history
            WHERE user_id = ?
            GROUP BY movie_id
            ORDER BY MAX(viewed_at) DESC
            """,
            (user_id,),
        )
        return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Data isolation check
# ---------------------------------------------------------------------------
def get_user_watchlist_movies(user_id: int, db_path: Optional[str] = None) -> List[int]:
    """Alias for get_watchlist, kept for clarity."""
    return get_watchlist(user_id, db_path)