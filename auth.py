"""Authentication: signup, login, logout with bcrypt password hashing."""

import bcrypt
from typing import Optional, Tuple

import database


def _resolve_db_path(db_path: Optional[str]) -> str:
    """Return the database path, falling back to the module default."""
    return db_path if db_path is not None else database.DB_PATH


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt. Returns the hash string."""
    pwd_bytes = password.encode("utf-8")
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(pwd_bytes, salt)
    return hashed.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a bcrypt hash. Returns True if valid."""
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"), password_hash.encode("utf-8")
        )
    except Exception:
        return False


def validate_username(username: str) -> Tuple[bool, str]:
    """Validate a username. Returns (is_valid, error_message)."""
    if not username or not username.strip():
        return False, "Username cannot be empty."
    username = username.strip()
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(username) > 30:
        return False, "Username must be at most 30 characters."
    if not username.replace("_", "").replace("-", "").isalnum():
        return False, "Username can only contain letters, numbers, underscores, and hyphens."
    return True, ""


def validate_password(password: str) -> Tuple[bool, str]:
    """Validate a password. Returns (is_valid, error_message)."""
    if not password:
        return False, "Password cannot be empty."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    return True, ""


def signup(
    username: str, password: str, db_path: Optional[str] = None
) -> Tuple[bool, str]:
    """Create a new user account. Returns (success, message)."""
    valid, msg = validate_username(username)
    if not valid:
        return False, msg

    valid, msg = validate_password(password)
    if not valid:
        return False, msg

    username = username.strip()
    password_hash = hash_password(password)
    db_path = _resolve_db_path(db_path)

    if database.create_user(username, password_hash, db_path):
        return True, "Account created successfully."
    return False, "Username already exists."


def login(
    username: str, password: str, db_path: Optional[str] = None
) -> Tuple[bool, str, Optional[int]]:
    """Authenticate a user. Returns (success, message, user_id)."""
    db_path = _resolve_db_path(db_path)
    user = database.get_user_by_username(username, db_path)
    if user is None:
        return False, "Invalid username or password.", None

    if verify_password(password, user["password_hash"]):
        return True, "Login successful.", user["id"]
    return False, "Invalid username or password.", None


def logout() -> None:
    """Clear the authentication session state."""
    import streamlit as st

    for key in ("auth_user_id", "auth_username", "authenticated"):
        st.session_state.pop(key, None)


def require_auth() -> Optional[int]:
    """Return the current user ID if authenticated, else None."""
    import streamlit as st

    if st.session_state.get("authenticated"):
        return st.session_state.get("auth_user_id")
    return None