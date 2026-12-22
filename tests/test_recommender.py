"""Tests for recommender.py: filters, empty results, duplicate titles,
TMDB mocking, recommendation reasons, on-demand fallback."""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import recommender
import auth
import database
import config


class TestFilters(unittest.TestCase):
    """Test the apply_filters function."""

    @classmethod
    def setUpClass(cls):
        cls.movies = pd.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "title": ["Movie A", "Movie B", "Movie C", "Movie D", "Movie E"],
            "genre": ["Drama,Crime", "Comedy,Romance", "Drama", "Action,Sci-Fi", "Drama,Thriller"],
            "original_language": ["en", "hi", "ja", "en", "ko"],
            "release_date": ["1994-09-23", "1995-10-19", "2001-07-20", "2020-10-23", "2019-05-30"],
            "vote_average": [8.7, 8.7, 8.5, 7.2, 8.6],
            "vote_count": [21862, 3731, 13093, 339, 14036],
        })

    def test_genre_filter_single(self):
        result = recommender.apply_filters(self.movies, genres=["Drama"])
        self.assertEqual(len(result), 3)
        self.assertIn("Movie A", result["title"].values)
        self.assertIn("Movie C", result["title"].values)
        self.assertIn("Movie E", result["title"].values)

    def test_genre_filter_multiple(self):
        result = recommender.apply_filters(self.movies, genres=["Drama", "Crime"])
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["title"], "Movie A")

    def test_year_range_filter(self):
        result = recommender.apply_filters(self.movies, year_range=(1990, 2000))
        self.assertEqual(len(result), 2)
        self.assertIn("Movie A", result["title"].values)
        self.assertIn("Movie B", result["title"].values)

    def test_language_filter(self):
        result = recommender.apply_filters(self.movies, languages=["ja"])
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["title"], "Movie C")

    def test_min_rating_filter(self):
        result = recommender.apply_filters(self.movies, min_rating=8.6)
        self.assertEqual(len(result), 3)
        self.assertNotIn("Movie D", result["title"].values)
        self.assertNotIn("Movie C", result["title"].values)

    def test_combined_filters(self):
        result = recommender.apply_filters(
            self.movies,
            genres=["Drama"],
            year_range=(1990, 2000),
            languages=["en"],
            min_rating=8.0,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["title"], "Movie A")

    def test_no_filters_returns_all(self):
        result = recommender.apply_filters(self.movies)
        self.assertEqual(len(result), 5)

    def test_empty_result(self):
        result = recommender.apply_filters(
            self.movies, languages=["sw"], min_rating=9.0
        )
        self.assertEqual(len(result), 0)


class TestGetAvailableGenres(unittest.TestCase):
    def test_genre_extraction(self):
        movies = pd.DataFrame({
            "genre": ["Drama,Crime", "Comedy,Romance", "Drama", "", None],
        })
        genres = recommender.get_available_genres(movies)
        self.assertEqual(genres, ["Comedy", "Crime", "Drama", "Romance"])


class TestGetAvailableLanguages(unittest.TestCase):
    def test_language_extraction(self):
        movies = pd.DataFrame({
            "original_language": ["en", "hi", "en", "ja"],
        })
        languages = recommender.get_available_languages(movies)
        self.assertEqual(languages, ["en", "hi", "ja"])


class TestGetYearRange(unittest.TestCase):
    def test_year_range(self):
        movies = pd.DataFrame({
            "release_date": ["1994-09-23", "2001-07-20", "1972-03-14"],
        })
        min_year, max_year = recommender.get_year_range(movies)
        self.assertEqual(min_year, 1972)
        self.assertEqual(max_year, 2001)


class TestDisplayTitle(unittest.TestCase):
    def test_title_with_year(self):
        row = pd.Series({
            "title": "The Lion King",
            "release_date": "1994-06-24",
        })
        self.assertEqual(recommender.get_display_title(row), "The Lion King (1994)")

    def test_title_without_year(self):
        row = pd.Series({
            "title": "Unknown Movie",
            "release_date": "",
        })
        self.assertEqual(recommender.get_display_title(row), "Unknown Movie")

    def test_title_with_invalid_date(self):
        row = pd.Series({
            "title": "Bad Date Movie",
            "release_date": "not-a-date",
        })
        self.assertEqual(recommender.get_display_title(row), "Bad Date Movie")


class TestGetMovieById(unittest.TestCase):
    """Test that movie lookup works by unique ID, not title."""

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(config.MOVIES_PKL):
            raise unittest.SkipTest(
                f"{config.MOVIES_PKL} not found. Run build_similarity.py first."
            )

    def test_get_movie_by_id(self):
        # The Shawshank Redemption has id=278
        row = recommender.get_movie_by_id(278)
        self.assertIsNotNone(row)
        self.assertEqual(row["title"], "The Shawshank Redemption")
        self.assertEqual(row["id"], 278)

    def test_get_movie_by_id_nonexistent(self):
        row = recommender.get_movie_by_id(99999999)
        self.assertIsNone(row)

    def test_get_movie_index_by_id(self):
        idx = recommender.get_movie_index_by_id(278)
        self.assertIsNotNone(idx)
        self.assertIsInstance(idx, int)

    def test_get_movie_index_by_id_nonexistent(self):
        idx = recommender.get_movie_index_by_id(99999999)
        self.assertIsNone(idx)


class TestRecommendationReason(unittest.TestCase):
    def test_shared_genres(self):
        selected = pd.Series({
            "title": "Movie A",
            "genre": "Drama,Crime",
            "original_language": "en",
            "release_date": "1994-09-23",
        })
        recommended = pd.Series({
            "title": "Movie B",
            "genre": "Drama,Thriller",
            "original_language": "en",
            "release_date": "1995-10-19",
        })
        reason = recommender.get_recommendation_reason(selected, recommended)
        self.assertIn("Drama", reason)
        self.assertIn("Because you liked Movie A", reason)

    def test_no_shared_data(self):
        selected = pd.Series({
            "title": "Movie A",
            "genre": "Horror",
            "original_language": "en",
            "release_date": "1994-09-23",
        })
        recommended = pd.Series({
            "title": "Movie B",
            "genre": "Comedy",
            "original_language": "ja",
            "release_date": "2001-07-20",
        })
        reason = recommender.get_recommendation_reason(selected, recommended)
        self.assertEqual(reason, "Because you liked Movie A.")


class TestRecommendDuplicateTitles(unittest.TestCase):
    """Test that duplicate titles are handled by unique ID."""

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(config.MOVIES_PKL):
            raise unittest.SkipTest(
                f"{config.MOVIES_PKL} not found. Run build_similarity.py first."
            )
        if not os.path.exists(config.SIMILARITY_PKL):
            raise unittest.SkipTest(
                f"{config.SIMILARITY_PKL} not found. Run build_similarity.py first."
            )

    def test_12_angry_men_1957(self):
        """12 Angry Men (1957) has id=389."""
        titles, posters, ids, reasons = recommender.recommend(389)
        self.assertEqual(len(titles), 5)
        self.assertNotIn("12 Angry Men (1957)", titles)
        self.assertEqual(len(reasons), 5)

    def test_12_angry_men_1997(self):
        """12 Angry Men (1997) has id=12219."""
        titles, posters, ids, reasons = recommender.recommend(12219)
        self.assertEqual(len(titles), 5)
        self.assertNotIn("12 Angry Men (1997)", titles)

    def test_selected_movie_not_in_results(self):
        titles, _, _, _ = recommender.recommend(278)  # Shawshank
        self.assertNotIn("The Shawshank Redemption", titles)

    def test_recommend_p1_parity(self):
        """Without filters, results must match P1 exactly."""
        titles_no_filter, _, _, _ = recommender.recommend(278)
        base_titles = [t.rsplit(" (", 1)[0] for t in titles_no_filter]
        expected = ["Cool Hand Luke", "A Prophet", "Carlito's Way",
                    "Synecdoche, New York", "The Chorus"]
        self.assertEqual(base_titles, expected)

    def test_recommend_with_filters(self):
        titles, _, _, _ = recommender.recommend(
            278, genres=["Drama"], min_rating=8.0
        )
        self.assertGreaterEqual(len(titles), 1)
        self.assertLessEqual(len(titles), 5)

    def test_recommend_empty_result(self):
        titles, posters, ids, reasons = recommender.recommend(
            278, languages=["sw"], min_rating=9.0
        )
        self.assertEqual(len(titles), 0)
        self.assertEqual(len(posters), 0)
        self.assertEqual(len(ids), 0)
        self.assertEqual(len(reasons), 0)

    def test_recommend_nonexistent_id(self):
        titles, posters, ids, reasons = recommender.recommend(99999999)
        self.assertEqual(len(titles), 0)
        self.assertEqual(len(posters), 0)
        self.assertEqual(len(ids), 0)
        self.assertEqual(len(reasons), 0)


class TestRatedMoviesExcluded(unittest.TestCase):
    """Test that already-rated movies are not recommended."""

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(config.MOVIES_PKL):
            raise unittest.SkipTest(
                f"{config.MOVIES_PKL} not found. Run build_similarity.py first."
            )
        if not os.path.exists(config.SIMILARITY_PKL):
            raise unittest.SkipTest(
                f"{config.SIMILARITY_PKL} not found. Run build_similarity.py first."
            )

    def setUp(self):
        """Create a test user."""
        database.init_db(database.DB_PATH)
        # Use a unique username to avoid conflicts
        auth.signup("test_rated_user", "password123", database.DB_PATH)
        self.user = database.get_user_by_username("test_rated_user", database.DB_PATH)

    def tearDown(self):
        """Clean up test user's ratings from the database."""
        conn = database.get_connection(database.DB_PATH)
        try:
            conn.execute(
                "DELETE FROM ratings WHERE user_id = ?", (self.user["id"],)
            )
            conn.execute(
                "DELETE FROM users WHERE id = ?", (self.user["id"],)
            )
            conn.commit()
        finally:
            conn.close()

    def test_rated_movie_not_in_recommendations(self):
        """A movie the user has rated should not appear in recommendations."""
        # Get recommendations for Shawshank (id=278) without any ratings
        titles_before, _, ids_before, _ = recommender.recommend(278)

        # Rate one of the recommended movies 5/5
        rated_id = ids_before[0]  # First recommended movie
        database.rate_movie(self.user["id"], rated_id, 5, database.DB_PATH)

        # Get recommendations again - the rated movie should be gone
        titles_after, _, ids_after, _ = recommender.recommend(
            278, user_id=self.user["id"]
        )

        self.assertNotIn(rated_id, ids_after)
        self.assertEqual(len(titles_after), 5)  # Still 5 results (different movie)


class TestLowRatingsLowerSimilar(unittest.TestCase):
    """Test that low ratings (1-2) lower similar movies, not raise them."""

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(config.MOVIES_PKL):
            raise unittest.SkipTest(
                f"{config.MOVIES_PKL} not found. Run build_similarity.py first."
            )
        if not os.path.exists(config.SIMILARITY_PKL):
            raise unittest.SkipTest(
                f"{config.SIMILARITY_PKL} not found. Run build_similarity.py first."
            )

    def setUp(self):
        """Create a test user."""
        database.init_db(database.DB_PATH)
        auth.signup("test_low_rating_user", "password123", database.DB_PATH)
        self.user = database.get_user_by_username("test_low_rating_user", database.DB_PATH)

    def tearDown(self):
        """Clean up test user's data from the database."""
        conn = database.get_connection(database.DB_PATH)
        try:
            conn.execute(
                "DELETE FROM ratings WHERE user_id = ?", (self.user["id"],)
            )
            conn.execute(
                "DELETE FROM users WHERE id = ?", (self.user["id"],)
            )
            conn.commit()
        finally:
            conn.close()

    def test_low_rating_decreases_similar_movies(self):
        """Rating a movie 1/5 should give a negative boost to similar-genre movies."""
        movies, _ = recommender.load_all_data()
        shawshank = movies[movies["id"] == 278].iloc[0]

        # Find another Drama movie that's not Shawshank
        drama_movies = movies[
            movies["genre"].apply(
                lambda g: "Drama" in [x.strip() for x in str(g).split(",")]
            )
        ]
        other_drama = drama_movies[drama_movies["id"] != 278].iloc[0]
        other_drama_id = int(other_drama["id"])

        # Get baseline recommendations for Shawshank without ratings
        titles_base, _, ids_base, _ = recommender.recommend(278)

        # Rate the other Drama movie 1/5 (very low)
        database.rate_movie(self.user["id"], other_drama_id, 1, database.DB_PATH)

        # Get recommendations with the low rating
        titles_low, _, ids_low, _ = recommender.recommend(
            278, user_id=self.user["id"]
        )

        # The low-rated movie itself should not appear (already rated filter)
        self.assertNotIn(other_drama_id, ids_low)

        # Still get 5 recommendations
        self.assertEqual(len(titles_low), 5)

        # Verify the low rating produces a negative boost (not positive)
        # by checking the personalization boost directly
        candidate = movies[movies["id"] == other_drama_id].iloc[0]
        # But since it's rated, it's excluded. Instead, find another Drama movie
        # not rated and check the boost is negative
        other_drama_2 = drama_movies[
            (drama_movies["id"] != 278) & (drama_movies["id"] != other_drama_id)
        ].iloc[0]
        candidate_2 = movies[movies["id"] == int(other_drama_2["id"])].iloc[0]
        ratings = {other_drama_id: 1}
        boost = recommender.get_personalization_boost(
            candidate_2, [], ratings, movies
        )
        self.assertLess(boost, 0, "Low rating should produce negative boost")


class TestTMDBMocked(unittest.TestCase):
    """Test TMDB functions with mocked responses."""

    def setUp(self):
        """Clear TMDB and poster caches before each test."""
        recommender._tmdb_cache.clear()
        recommender._poster_cache.clear()
        recommender._poster_cache_time.clear()

    def test_fetch_poster_with_key(self):
        with patch("recommender.requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.raise_for_status = MagicMock()
            mock_response.json.return_value = {"poster_path": "/abc123.jpg"}
            mock_get.return_value = mock_response

            # Clear cache
            recommender._poster_cache.clear()
            recommender._poster_cache_time.clear()

            result = recommender.fetch_poster(278)
            self.assertEqual(result, "https://image.tmdb.org/t/p/w500/abc123.jpg")

    def test_fetch_poster_no_key(self):
        """When no TMDB API key, should return placeholder."""
        original_key = config.TMDB_API_KEY
        config.TMDB_API_KEY = ""
        try:
            recommender._poster_cache.clear()
            recommender._poster_cache_time.clear()
            result = recommender.fetch_poster(278)
            self.assertEqual(result, config.PLACEHOLDER_POSTER)
        finally:
            config.TMDB_API_KEY = original_key

    def test_fetch_poster_api_failure(self):
        """When TMDB API fails, should return placeholder."""
        original_key = config.TMDB_API_KEY
        config.TMDB_API_KEY = "fake_key"
        try:
            with patch("recommender.requests.get") as mock_get:
                mock_get.side_effect = Exception("Network error")

                recommender._poster_cache.clear()
                recommender._poster_cache_time.clear()
                result = recommender.fetch_poster(278)
                self.assertEqual(result, config.PLACEHOLDER_POSTER)
        finally:
            config.TMDB_API_KEY = original_key

    def test_fetch_cast(self):
        with patch("recommender._tmdb_get") as mock_tmdb:
            mock_tmdb.return_value = {
                "cast": [
                    {"name": "Actor One"},
                    {"name": "Actor Two"},
                    {"name": "Actor Three"},
                    {"name": "Actor Four"},
                    {"name": "Actor Five"},
                    {"name": "Actor Six"},
                ]
            }
            cast = recommender.fetch_cast(278)
            self.assertEqual(len(cast), 5)
            self.assertEqual(cast, ["Actor One", "Actor Two", "Actor Three",
                                    "Actor Four", "Actor Five"])

    def test_fetch_cast_no_key(self):
        original_key = config.TMDB_API_KEY
        config.TMDB_API_KEY = ""
        try:
            cast = recommender.fetch_cast(278)
            self.assertEqual(cast, [])
        finally:
            config.TMDB_API_KEY = original_key

    def test_fetch_trailer_key(self):
        with patch("recommender._tmdb_get") as mock_tmdb:
            mock_tmdb.return_value = {
                "results": [
                    {"type": "Trailer", "official": True, "site": "YouTube",
                     "key": "abc123trailer"},
                ]
            }
            key = recommender.fetch_trailer_key(278)
            self.assertEqual(key, "abc123trailer")

    def test_fetch_trailer_key_prefers_official(self):
        """Official trailer should be preferred over non-official."""
        with patch("recommender._tmdb_get") as mock_tmdb:
            mock_tmdb.return_value = {
                "results": [
                    {"type": "Trailer", "official": False, "site": "YouTube",
                     "key": "nonofficial"},
                    {"type": "Trailer", "official": True, "site": "YouTube",
                     "key": "official123"},
                ]
            }
            key = recommender.fetch_trailer_key(278)
            self.assertEqual(key, "official123")

    def test_fetch_trailer_key_none(self):
        with patch("recommender._tmdb_get") as mock_tmdb:
            mock_tmdb.return_value = {"results": []}
            key = recommender.fetch_trailer_key(278)
            self.assertIsNone(key)

    def test_tmdb_get_no_key(self):
        original_key = config.TMDB_API_KEY
        config.TMDB_API_KEY = ""
        try:
            result = recommender._tmdb_get("/movie/278")
            self.assertIsNone(result)
        finally:
            config.TMDB_API_KEY = original_key


class TestOnDemandFallback(unittest.TestCase):
    """Test that strict filters trigger on-demand similarity computation."""

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(config.MOVIES_PKL):
            raise unittest.SkipTest(
                f"{config.MOVIES_PKL} not found. Run build_similarity.py first."
            )
        if not os.path.exists(config.SIMILARITY_PKL):
            raise unittest.SkipTest(
                f"{config.SIMILARITY_PKL} not found. Run build_similarity.py first."
            )

    def test_strict_filters_fallback(self):
        """With very strict filters, on-demand should kick in."""
        titles, _, _, _ = recommender.recommend(
            278,  # Shawshank
            languages=["sw"],  # Swahili - unlikely in top-200
            min_rating=9.0,
        )
        # Should return empty (no Swahili movies with 9.0 rating similar to Shawshank)
        # but should not crash
        self.assertIsInstance(titles, list)

    def test_on_demand_returns_results_when_top200_empty(self):
        """On-demand should find movies that top-200 misses."""
        # This test verifies the fallback doesn't crash; exact results
        # depend on the data
        titles, posters, ids, reasons = recommender.recommend(
            278,
            genres=["Film-Noir"],  # Rare genre, likely not in top-200
            min_rating=8.0,
        )
        self.assertIsInstance(titles, list)
        self.assertEqual(len(titles), len(posters))
        self.assertEqual(len(titles), len(ids))
        self.assertEqual(len(titles), len(reasons))


class TestPopularMovies(unittest.TestCase):
    """Test get_popular_movies."""

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(config.MOVIES_PKL):
            raise unittest.SkipTest(
                f"{config.MOVIES_PKL} not found. Run build_similarity.py first."
            )

    def test_popular_returns_results(self):
        popular = recommender.get_popular_movies()
        self.assertEqual(len(popular), config.POPULAR_MOVIES_COUNT)

    def test_popular_with_filters(self):
        popular = recommender.get_popular_movies(
            genres=["Drama"], min_rating=8.0
        )
        self.assertGreaterEqual(len(popular), 1)

    def test_popular_empty_with_restrictive_filters(self):
        popular = recommender.get_popular_movies(
            languages=["sw"], min_rating=9.0
        )
        self.assertEqual(len(popular), 0)

    def test_popular_respects_limit(self):
        popular = recommender.get_popular_movies(limit=3)
        self.assertEqual(len(popular), 3)


# ---------------------------------------------------------------------------
# Auth tests (temporary SQLite database)
# ---------------------------------------------------------------------------
class TestAuth(unittest.TestCase):
    """Test signup, login, logout with a temporary database."""

    def setUp(self):
        """Create a temporary database for each test."""
        import tempfile
        self.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp_db.close()
        self.db_path = self.tmp_db.name
        database.init_db(self.db_path)

    def tearDown(self):
        """Remove the temporary database."""
        import os
        try:
            os.unlink(self.db_path)
        except OSError:
            pass

    def test_signup_success(self):
        ok, msg = auth.signup("alice", "password123", self.db_path)
        self.assertTrue(ok)
        self.assertEqual(msg, "Account created successfully.")

    def test_signup_duplicate_username(self):
        auth.signup("alice", "password123", self.db_path)
        ok, msg = auth.signup("alice", "differentpass", self.db_path)
        self.assertFalse(ok)
        self.assertEqual(msg, "Username already exists.")

    def test_signup_short_username(self):
        ok, msg = auth.signup("ab", "password123", self.db_path)
        self.assertFalse(ok)
        self.assertIn("at least 3 characters", msg)

    def test_signup_short_password(self):
        ok, msg = auth.signup("alice", "short", self.db_path)
        self.assertFalse(ok)
        self.assertIn("at least 6 characters", msg)

    def test_signup_empty_username(self):
        ok, msg = auth.signup("", "password123", self.db_path)
        self.assertFalse(ok)
        self.assertIn("cannot be empty", msg)

    def test_login_success(self):
        auth.signup("alice", "password123", self.db_path)
        ok, msg, user_id = auth.login("alice", "password123", self.db_path)
        self.assertTrue(ok)
        self.assertIsNotNone(user_id)

    def test_login_wrong_password(self):
        auth.signup("alice", "password123", self.db_path)
        ok, msg, user_id = auth.login("alice", "wrongpass", self.db_path)
        self.assertFalse(ok)
        self.assertIsNone(user_id)
        self.assertEqual(msg, "Invalid username or password.")

    def test_login_nonexistent_user(self):
        ok, msg, user_id = auth.login("ghost", "password123", self.db_path)
        self.assertFalse(ok)
        self.assertIsNone(user_id)

    def test_password_hash_not_plaintext(self):
        """Verify password is hashed, not stored in plaintext."""
        auth.signup("alice", "secretpassword", self.db_path)
        user = database.get_user_by_username("alice", self.db_path)
        self.assertIsNotNone(user)
        self.assertNotEqual(user["password_hash"], "secretpassword")
        # Verify bcrypt can still verify it
        self.assertTrue(auth.verify_password("secretpassword", user["password_hash"]))
        self.assertFalse(auth.verify_password("wrong", user["password_hash"]))

    def test_data_persists_after_restart(self):
        """Data written to the DB is still there after re-opening."""
        auth.signup("bob", "password123", self.db_path)
        # Re-init (simulates app restart)
        database.init_db(self.db_path)
        user = database.get_user_by_username("bob", self.db_path)
        self.assertIsNotNone(user)
        self.assertEqual(user["username"], "bob")

    def test_user_data_isolation(self):
        """One user cannot see another user's watchlist/ratings."""
        auth.signup("alice", "pass123", self.db_path)
        auth.signup("bob", "pass123", self.db_path)

        alice = database.get_user_by_username("alice", self.db_path)
        bob = database.get_user_by_username("bob", self.db_path)

        database.add_to_watchlist(alice["id"], 278, self.db_path)
        database.rate_movie(bob["id"], 238, 5, self.db_path)

        # Alice's watchlist should only contain her own movie
        alice_wl = database.get_watchlist(alice["id"], self.db_path)
        self.assertIn(278, alice_wl)
        self.assertNotIn(238, alice_wl)

        # Bob's ratings should only contain his own movie
        bob_ratings = database.get_user_ratings(bob["id"], self.db_path)
        self.assertIn(238, bob_ratings)
        self.assertNotIn(278, bob_ratings)

    def test_watchlist_add_remove(self):
        auth.signup("alice", "pass123", self.db_path)
        user = database.get_user_by_username("alice", self.db_path)

        # Add to watchlist
        ok = database.add_to_watchlist(user["id"], 278, self.db_path)
        self.assertTrue(ok)

        # Already present → False
        ok = database.add_to_watchlist(user["id"], 278, self.db_path)
        self.assertFalse(ok)

        # Check membership
        self.assertTrue(database.is_in_watchlist(user["id"], 278, self.db_path))

        # Remove
        ok = database.remove_from_watchlist(user["id"], 278, self.db_path)
        self.assertTrue(ok)
        self.assertFalse(database.is_in_watchlist(user["id"], 278, self.db_path))

    def test_rating_operations(self):
        auth.signup("alice", "pass123", self.db_path)
        user = database.get_user_by_username("alice", self.db_path)

        # Rate a movie
        ok = database.rate_movie(user["id"], 278, 5, self.db_path)
        self.assertTrue(ok)

        # Get rating
        rating = database.get_user_rating(user["id"], 278, self.db_path)
        self.assertEqual(rating, 5)

        # Update rating
        database.rate_movie(user["id"], 278, 3, self.db_path)
        rating = database.get_user_rating(user["id"], 278, self.db_path)
        self.assertEqual(rating, 3)

        # Invalid rating
        ok = database.rate_movie(user["id"], 278, 6, self.db_path)
        self.assertFalse(ok)
        ok = database.rate_movie(user["id"], 278, 0, self.db_path)
        self.assertFalse(ok)

    def test_watch_history(self):
        auth.signup("alice", "pass123", self.db_path)
        user = database.get_user_by_username("alice", self.db_path)

        database.add_watch_history(user["id"], 278, self.db_path)
        database.add_watch_history(user["id"], 238, self.db_path)

        history = database.get_watch_history(user["id"], self.db_path)
        self.assertIn(278, history)
        self.assertIn(238, history)


if __name__ == "__main__":
    unittest.main()