import unittest

from multivector.query_cache import QueryEmbeddingCache


class QueryEmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0

    def cache(self, **options):
        return QueryEmbeddingCache(clock=lambda: self.now, **options)

    def test_session_and_exact_query_and_identity_are_required(self):
        cache = self.cache()
        value = object()
        cache.put("request", "question", ("model", "revision"), value)
        self.assertIs(cache.get("request", "question", ("model", "revision")), value)
        self.assertIsNone(cache.get("other", "question", ("model", "revision")))
        self.assertIsNone(cache.get("request", "question", ("model", "changed")))
        self.assertIsNone(cache.get("request", "other question", ("model", "revision")))

    def test_new_query_replaces_previous_query_within_session(self):
        cache = self.cache()
        cache.put("request", "old", "encoder", "first")
        cache.put("request", "new", "encoder", "second")
        self.assertIsNone(cache.get("request", "old", "encoder"))
        self.assertEqual(cache.get("request", "new", "encoder"), "second")
        self.assertEqual(len(cache), 1)

    def test_expired_session_is_evicted(self):
        cache = self.cache(ttl_seconds=5)
        cache.put("request", "question", "encoder", "vector")
        self.now = 5
        self.assertIsNone(cache.get("request", "question", "encoder"))
        self.assertEqual(len(cache), 0)

    def test_access_extends_idle_ttl(self):
        cache = self.cache(ttl_seconds=5)
        cache.put("request", "question", "encoder", "vector")
        self.now = 4
        self.assertEqual(cache.get("request", "question", "encoder"), "vector")
        self.now = 8
        self.assertEqual(cache.get("request", "question", "encoder"), "vector")

    def test_least_recently_used_session_is_evicted_at_limit(self):
        cache = self.cache(max_sessions=2)
        cache.put("first", "q", "encoder", "a")
        cache.put("second", "q", "encoder", "b")
        cache.get("first", "q", "encoder")
        cache.put("third", "q", "encoder", "c")
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.get("second", "q", "encoder"))
        self.assertEqual(cache.get("first", "q", "encoder"), "a")

    def test_encoder_entries_per_session_are_bounded(self):
        cache = self.cache(max_entries_per_session=2)
        cache.put("request", "q", "a", "first")
        cache.put("request", "q", "b", "second")
        cache.get("request", "q", "a")
        cache.put("request", "q", "c", "third")
        self.assertIsNone(cache.get("request", "q", "b"))
        self.assertEqual(cache.get("request", "q", "a"), "first")

    def test_clear_removes_all_sessions(self):
        cache = self.cache()
        cache.put("request", "q", "encoder", "vector")
        cache.clear()
        self.assertEqual(len(cache), 0)

    def test_invalid_session_ids_are_rejected(self):
        cache = self.cache()
        for value in (None, True, 1, "", " ", "a" * 129):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cache.get(value, "q", "encoder")

    def test_invalid_cache_limits_are_rejected(self):
        for settings in (
            {"max_sessions": 0},
            {"max_sessions": True},
            {"ttl_seconds": 0},
            {"ttl_seconds": float("nan")},
            {"ttl_seconds": float("inf")},
            {"ttl_seconds": True},
            {"max_entries_per_session": 0},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.cache(**settings)
