"""AppTest UI flow tests: signup, login, search, filters, detail, watchlist,
rating, logout. Uses a temporary SQLite database."""

import os
import sys
import tempfile
import unittest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamlit.testing.v1 import AppTest

import database


class TestAppFlows(unittest.TestCase):
    """End-to-end UI flow tests using Streamlit's AppTest."""

    def setUp(self):
        """Use a temporary database file for each test."""
        self.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp_db.close()
        self.db_path = self.tmp_db.name
        # Point database module at the temp db
        database.DB_PATH = self.db_path
        database.init_db(self.db_path)

    def tearDown(self):
        """Remove the temporary database."""
        import os
        try:
            os.unlink(self.db_path)
        except OSError:
            pass

    def _get_app(self):
        """Create an AppTest instance for app.py."""
        app_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py"
        )
        return AppTest.from_file(app_path, default_timeout=10)

    def _session_get(self, at, key, default=None):
        """Safely read a session state value."""
        try:
            return at.session_state[key]
        except (KeyError, AttributeError):
            return default

    def _get_ui_text(self, at) -> str:
        """Concatenate visible text from all text elements, excluding CSS."""
        parts = []
        # Main area elements
        for attr in ("markdown", "subheader", "title", "text", "caption", "header"):
            elements = getattr(at, attr, [])
            for m in elements:
                try:
                    val = str(m.value)
                    if val.startswith("<style>") or val.startswith("/*"):
                        continue
                    parts.append(val)
                except AttributeError:
                    pass
        # Sidebar elements
        try:
            sidebar = at.sidebar
            for attr in ("markdown", "subheader", "title", "text", "caption", "header"):
                elements = getattr(sidebar, attr, [])
                for m in elements:
                    try:
                        val = str(m.value)
                        if val.startswith("<style>") or val.startswith("/*"):
                            continue
                        parts.append(val)
                    except AttributeError:
                        pass
        except Exception:
            pass
        return " ".join(parts)

    def _login_user(self, at, username: str, password: str):
        """Helper: log in via the sidebar login form."""
        at.text_input(key="sidebar_login_username").input(username)
        at.text_input(key="sidebar_login_password").input(password)
        at.button(key="sidebar_login_submit").click()
        at.run()

    def _signup_user(self, at, username: str, password: str):
        """Helper: sign up via the sidebar signup form."""
        at.text_input(key="sidebar_signup_username").input(username)
        at.text_input(key="sidebar_signup_password").input(password)
        at.button(key="sidebar_signup_submit").click()
        at.run()

    def test_signup_flow(self):
        """Test: visit home → see signup/login → sign up → success message."""
        at = self._get_app().run()
        # Not authenticated
        self.assertFalse(self._session_get(at, "authenticated"))
        # Submit signup form (sidebar keys)
        self._signup_user(at, "apptest_user", "password123")
        # Check for success message
        all_text = self._get_ui_text(at)
        self.assertTrue(
            any("success" in t.lower() for t in all_text.split("\n"))
            or any("success" in str(t).lower() for t in at.success)
            or any("success" in str(t).lower() for t in at.toast)
        )

    def test_login_flow(self):
        """Test: sign up first via DB, then log in via UI."""
        import auth
        auth.signup("apptest_login", "password123", self.db_path)

        at = self._get_app().run()
        self._login_user(at, "apptest_login", "password123")
        self.assertTrue(self._session_get(at, "authenticated") is True)
        self.assertEqual(self._session_get(at, "auth_username"), "apptest_login")

    def test_wrong_password(self):
        """Test: log in with wrong password → not authenticated."""
        import auth
        auth.signup("apptest_wrong", "password123", self.db_path)

        at = self._get_app().run()
        self._login_user(at, "apptest_wrong", "wrongpass")
        self.assertFalse(self._session_get(at, "authenticated"))

    def test_duplicate_username(self):
        """Test: sign up with existing username → not authenticated."""
        import auth
        auth.signup("apptest_dup", "password123", self.db_path)

        at = self._get_app().run()
        self._signup_user(at, "apptest_dup", "password123")
        self.assertFalse(self._session_get(at, "authenticated"))

    def test_guest_can_browse(self):
        """Test: guest user can see popular movies section."""
        at = self._get_app().run()
        self.assertFalse(self._session_get(at, "authenticated"))
        all_text = self._get_ui_text(at)
        self.assertIn("Popular Movies", all_text)
        self.assertIn("Find similar movies", all_text)

    def test_filters_section_exists(self):
        """Test: filters section is present on landing page."""
        at = self._get_app().run()
        all_text = self._get_ui_text(at)
        self.assertIn("Filters", all_text)

    def test_logout_flow(self):
        """Test: log in → click logout → back to auth view."""
        import auth
        auth.signup("apptest_logout", "password123", self.db_path)

        at = self._get_app().run()
        self._login_user(at, "apptest_logout", "password123")
        self.assertTrue(self._session_get(at, "authenticated") is True)

        # Click logout via sidebar button (key "sidebar_logout")
        at.button(key="sidebar_logout").click()
        at.run()
        self.assertFalse(self._session_get(at, "authenticated"))

    # ------------------------------------------------------------------
    # Missing flows: search, detail page, back navigation, watchlist, rating
    # ------------------------------------------------------------------
    def test_search_flow(self):
        """Test: select a movie from dropdown → click Show recommendations → results appear."""
        at = self._get_app().run()
        self.assertFalse(self._session_get(at, "authenticated"))

        # Select "The Shawshank Redemption (1994)" from the dropdown
        at.selectbox(key="landing_movie_select").set_value(
            "The Shawshank Redemption (1994)"
        )
        at.run()

        # Click "Show recommendations"
        at.button(key="landing_show_recs").click()
        at.run()

        # Should now show recommendations heading
        all_text = self._get_ui_text(at)
        self.assertIn("Because you liked", all_text)

    def test_detail_page_flow(self):
        """Test: click View details on a popular movie → detail page opens."""
        at = self._get_app().run()
        self.assertFalse(self._session_get(at, "authenticated"))

        # Click "View details" on The Shawshank Redemption (id=278) in popular movies
        at.button(key="pop_detail_278").click()
        at.run()

        # Should now be on detail page
        self.assertEqual(self._session_get(at, "page"), "detail")
        all_text = self._get_ui_text(at)
        self.assertIn("The Shawshank Redemption", all_text)

    def test_back_navigation_flow(self):
        """Test: go to detail page → click Back to home → return to landing."""
        at = self._get_app().run()
        self.assertFalse(self._session_get(at, "authenticated"))

        # Go to detail page
        at.button(key="pop_detail_278").click()
        at.run()
        self.assertEqual(self._session_get(at, "page"), "detail")

        # Click "Back to home"
        at.button(key="detail_back").click()
        at.run()
        self.assertEqual(self._session_get(at, "page"), "landing")

    def test_watchlist_add_remove_flow(self):
        """Test: log in → add movie to watchlist → remove from watchlist."""
        import auth
        auth.signup("apptest_wl", "password123", self.db_path)

        at = self._get_app().run()
        self._login_user(at, "apptest_wl", "password123")
        self.assertTrue(self._session_get(at, "authenticated") is True)

        # Get user id
        user = database.get_user_by_username("apptest_wl", self.db_path)

        # Add The Shawshank Redemption (id=278) to watchlist via popular movie card
        at.button(key="pop_wl_278").click()
        at.run()

        # Verify in database
        self.assertTrue(database.is_in_watchlist(user["id"], 278, self.db_path))

        # Remove from watchlist (same button now says "✓ Watchlist")
        at.button(key="pop_wl_278").click()
        at.run()

        # Verify removed from database
        self.assertFalse(database.is_in_watchlist(user["id"], 278, self.db_path))

    def test_rating_flow(self):
        """Test: log in → go to detail page → rate the movie → success."""
        import auth
        auth.signup("apptest_rate", "password123", self.db_path)

        at = self._get_app().run()
        self._login_user(at, "apptest_rate", "password123")
        self.assertTrue(self._session_get(at, "authenticated") is True)

        # Get user id
        user = database.get_user_by_username("apptest_rate", self.db_path)

        # Go to detail page for The Shawshank Redemption (id=278)
        at.button(key="pop_detail_278").click()
        at.run()
        self.assertEqual(self._session_get(at, "page"), "detail")

        # Set rating to 5 and save
        at.select_slider(key="detail_rate_278").set_value(5)
        at.button(key="detail_save_rate_278").click()
        at.run()

        # Verify rating was saved in database
        rating = database.get_user_rating(user["id"], 278, self.db_path)
        self.assertEqual(rating, 5)


if __name__ == "__main__":
    unittest.main()