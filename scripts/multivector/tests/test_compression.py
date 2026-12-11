import unittest

import numpy as np

from multivector.compression import compress_document, compress_vectors


class CompressionTests(unittest.TestCase):
    def test_full_retains_every_vector_even_below_budget(self):
        vectors = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0]], dtype=np.float16)
        result = compress_vectors(vectors, method="full", max_vectors=1)
        np.testing.assert_array_equal(result, vectors)
        self.assertEqual(result.dtype, np.float16)

    def test_budget_above_document_length_preserves_vectors(self):
        vectors = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
        for method in ("cosine", "clustering"):
            with self.subTest(method=method):
                np.testing.assert_array_equal(
                    compress_vectors(vectors, method=method, max_vectors=3), vectors
                )

    def test_attention_retains_highest_scores_with_stable_ties(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        result = compress_vectors(
            vectors,
            method="attention",
            max_vectors=2,
            attention_scores=[0.2, 0.8, 0.1, 0.8],
        )
        np.testing.assert_array_equal(result, [[0.0, 1.0], [0.0, -1.0]])

    def test_attention_accepts_column_scores(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = compress_vectors(
            vectors, method="attention", max_vectors=1, attention_scores=[[0.1], [0.9]]
        )
        np.testing.assert_array_equal(result, [[0.0, 1.0]])

    def test_attention_refuses_missing_scores_when_reduction_is_needed(self):
        with self.assertRaisesRegex(ValueError, "attention_scores"):
            compress_vectors(np.eye(2), method="attention", max_vectors=1)

    def test_attention_noop_does_not_require_scores(self):
        np.testing.assert_array_equal(
            compress_vectors(np.eye(2), method="attention", max_vectors=2), np.eye(2)
        )

    def test_attention_refuses_misaligned_nonfinite_and_negative_scores(self):
        for scores in ([1.0], [1.0, np.nan], [1.0, np.inf], [1.0, -0.1], [[1.0, 2.0]]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                compress_vectors(
                    np.eye(2),
                    method="attention",
                    max_vectors=1,
                    attention_scores=scores,
                )

    def test_cosine_retains_two_opposite_directions(self):
        vectors = np.array([[3.0, 0.0], [1.0, 0.0], [-5.0, 0.0], [-1.0, 0.0]])
        result = compress_vectors(vectors, method="cosine", max_vectors=2)
        np.testing.assert_allclose(result, [[1.0, 0.0], [-1.0, 0.0]], atol=1e-7)

    def test_cosine_refines_seeds_to_normalized_cluster_means(self):
        vectors = np.array([[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0], [-0.8, -0.6]])
        result = compress_vectors(vectors, method="cosine", max_vectors=2)
        expected = np.array([[0.9486833, 0.31622777], [-0.9486833, -0.31622777]])
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_clustering_returns_normalized_ward_cluster_means(self):
        vectors = np.array([[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0], [-0.8, -0.6]])
        result = compress_vectors(vectors, method="clustering", max_vectors=2)
        expected = np.array([[0.9486833, 0.31622777], [-0.9486833, -0.31622777]])
        np.testing.assert_allclose(result, expected, atol=1e-6)

    def test_clustering_returns_exact_budget_despite_tied_distances(self):
        vectors = np.repeat([[1.0, 0.0]], 6, axis=0)
        result = compress_vectors(vectors, method="clustering", max_vectors=3)
        np.testing.assert_array_equal(result, [[1.0, 0.0]] * 3)

    def test_cosine_empty_clusters_are_deterministic_and_finite(self):
        vectors = np.repeat([[1.0, 0.0]], 6, axis=0)
        first = compress_vectors(vectors, method="cosine", max_vectors=3)
        second = compress_vectors(vectors, method="cosine", max_vectors=3)
        np.testing.assert_array_equal(first, [[1.0, 0.0]] * 3)
        np.testing.assert_array_equal(first, second)

    def test_zero_vectors_and_cancelling_centroids_remain_finite(self):
        for vectors in (np.zeros((4, 2)), np.array([[1.0, 0.0], [-1.0, 0.0]])):
            for method in ("cosine", "clustering"):
                with self.subTest(method=method, vectors=vectors):
                    result = compress_vectors(vectors, method=method, max_vectors=1)
                    self.assertEqual(result.shape, (1, 2))
                    self.assertTrue(np.isfinite(result).all())

    def test_compression_does_not_mutate_input(self):
        vectors = np.array([[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0]])
        original = vectors.copy()
        for method in ("cosine", "clustering", "attention"):
            with self.subTest(method=method):
                compress_vectors(
                    vectors,
                    method=method,
                    max_vectors=1,
                    attention_scores=[0.1, 0.9, 0.2],
                )
                np.testing.assert_array_equal(vectors, original)

    def test_rejects_invalid_shapes_types_nonfinite_and_empty_vectors(self):
        invalid = (
            np.zeros(2),
            np.zeros((2, 2, 2)),
            np.empty((0, 2)),
            np.empty((2, 0)),
            np.array([[1, 2]]),
            np.array([[np.nan, 0.0]]),
            np.array([[np.inf, 0.0]]),
            np.array([[1.0 + 1.0j, 0.0]]),
            np.array([["a", "b"]]),
        )
        for vectors in invalid:
            with (
                self.subTest(vectors=vectors),
                self.assertRaises((ValueError, TypeError)),
            ):
                compress_vectors(vectors)

    def test_rejects_nonpositive_and_noninteger_budgets(self):
        for budget in (0, -1, 1.5, True, "2", None):
            with (
                self.subTest(budget=budget),
                self.assertRaises((ValueError, TypeError)),
            ):
                compress_vectors(np.eye(2), method="full", max_vectors=budget)

    def test_rejects_unknown_method_even_when_document_is_short(self):
        with self.assertRaises(ValueError):
            compress_vectors(np.eye(2), method="unknown", max_vectors=64)

    def test_cosine_rejects_invalid_refinement_iterations(self):
        for iterations in (0, -1, 1.5, True):
            with (
                self.subTest(iterations=iterations),
                self.assertRaises((ValueError, TypeError)),
            ):
                compress_vectors(
                    np.eye(2), method="cosine", max_vectors=1, iterations=iterations
                )

    def test_preserve_policy_counts_prompts_within_total_budget(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [2.0, 2.0]])
        result = compress_document(
            vectors,
            method="clustering",
            max_vectors=2,
            visual_mask=[True, True, True, False],
            prompt_policy="preserve",
        )
        np.testing.assert_array_equal(result, [[2.0, 2.0], [0.0, 1.0]])

    def test_preserve_attention_accepts_full_or_visual_only_scores(self):
        vectors = np.array(
            [[7.0, 7.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [-7.0, -7.0]]
        )
        mask = [False, True, True, True, False]
        for scores in ([0.1, 0.9, 0.3], [10.0, 0.1, 0.9, 0.3, 10.0]):
            with self.subTest(scores=scores):
                result = compress_document(
                    vectors,
                    method="attention",
                    max_vectors=3,
                    attention_scores=scores,
                    visual_mask=mask,
                    prompt_policy="preserve",
                )
                np.testing.assert_array_equal(
                    result, [[7.0, 7.0], [-7.0, -7.0], [0.0, 1.0]]
                )

    def test_preserve_policy_requires_exact_boolean_visual_mask(self):
        for mask in (None, [1, 0], [True], [[True], [False]]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                compress_document(
                    np.eye(2), max_vectors=1, visual_mask=mask, prompt_policy="preserve"
                )

    def test_preserve_policy_refuses_budget_consumed_by_prompts(self):
        with self.assertRaises(ValueError):
            compress_document(
                np.eye(3),
                method="attention",
                max_vectors=2,
                attention_scores=[0.3],
                visual_mask=[False, True, False],
                prompt_policy="preserve",
            )

    def test_preserve_policy_refuses_compression_without_visual_tokens(self):
        with self.assertRaises(ValueError):
            compress_document(
                np.eye(3),
                method="cosine",
                max_vectors=2,
                visual_mask=[False, False, False],
                prompt_policy="preserve",
            )

    def test_include_policy_does_not_require_a_visual_mask(self):
        result = compress_document(
            np.eye(2),
            method="attention",
            max_vectors=1,
            attention_scores=[0.1, 0.9],
            prompt_policy="include",
        )
        np.testing.assert_array_equal(result, [[0.0, 1.0]])

    def test_unknown_prompt_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            compress_document(np.eye(2), prompt_policy="drop")

    def test_cosine_normalization_handles_large_finite_float_values(self):
        vectors = np.array([[1e308, 0.0], [5e307, 0.0], [-1e308, 0.0], [-5e307, 0.0]])
        result = compress_vectors(vectors, method="cosine", max_vectors=2)
        np.testing.assert_array_equal(result, [[1.0, 0.0], [-1.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
