from numbers import Integral

import numpy as np

METHODS = ("full", "attention", "cosine", "clustering")
PROMPT_POLICIES = ("include", "preserve")


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _vectors(vectors):
    values = np.asarray(vectors)
    if values.ndim != 2 or min(values.shape) == 0:
        raise ValueError("vectors must have nonempty shape [tokens, dimension]")
    if values.dtype.kind != "f":
        raise TypeError("vectors must use a real floating-point dtype")
    if not np.isfinite(values).all():
        raise ValueError("vectors must contain only finite values")
    return values


def _normalized(values):
    values = np.asarray(values, dtype=np.float64)
    scales = np.max(np.abs(values), axis=1, keepdims=True)
    scaled = np.divide(values, scales, out=np.zeros_like(values), where=scales > 0)
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    return np.divide(scaled, norms, out=np.zeros_like(scaled), where=norms > 0)


def _attention_scores(scores, count):
    if scores is None:
        raise ValueError("attention_scores are required for attention compression")
    values = np.asarray(scores)
    if values.shape == (count, 1):
        values = values[:, 0]
    if values.shape != (count,):
        raise ValueError(f"attention_scores must have shape [{count}] or [{count}, 1]")
    if values.dtype.kind not in "fiu":
        raise TypeError("attention_scores must be real numeric values")
    values = values.astype(np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("attention_scores must be finite and nonnegative")
    return values


def _fps(values, count):
    mean = _normalized(values.mean(axis=0, keepdims=True))[0]
    first = int(np.argmax(values @ mean))
    indices = np.empty(count, dtype=np.int64)
    indices[0] = first
    selected = np.zeros(len(values), dtype=bool)
    selected[first] = True
    coverage = values @ values[first]
    for index in range(1, count):
        candidates = np.where(selected, np.inf, coverage)
        chosen = int(np.argmin(candidates))
        indices[index] = chosen
        selected[chosen] = True
        coverage = np.maximum(coverage, values @ values[chosen])
    return values[indices].copy()


def _cosine(values, count, iterations):
    points = _normalized(values)
    centers = _fps(points, count)
    previous = None
    for _ in range(iterations):
        assignments = np.argmax(points @ centers.T, axis=1)
        if previous is not None and np.array_equal(assignments, previous):
            break
        updated = centers.copy()
        for cluster in range(count):
            members = points[assignments == cluster]
            if len(members):
                mean = members.mean(axis=0, keepdims=True)
                if np.linalg.norm(mean) > 0:
                    updated[cluster] = _normalized(mean)[0]
        centers = updated
        previous = assignments
    return centers.astype(np.float32)


def _clustering(values, count):
    from scipy.cluster.hierarchy import cut_tree, linkage

    points = _normalized(values)
    hierarchy = linkage(points, method="ward", metric="euclidean")
    labels = cut_tree(hierarchy, n_clusters=[count])[:, 0]
    clusters = sorted(
        np.unique(labels), key=lambda label: int(np.flatnonzero(labels == label)[0])
    )
    means = np.stack([points[labels == label].mean(axis=0) for label in clusters])
    return _normalized(means).astype(np.float32)


def compress_vectors(
    vectors,
    method="full",
    max_vectors=64,
    attention_scores=None,
    seed=0,
    iterations=12,
):
    values = _vectors(vectors)
    if method not in METHODS:
        raise ValueError(
            f"Unknown compression method {method!r}; choose from {METHODS}"
        )
    count = _positive_integer(max_vectors, "max_vectors")
    if method == "cosine":
        iterations = _positive_integer(iterations, "iterations")
    if method == "full" or len(values) <= count:
        return values
    if method == "attention":
        scores = _attention_scores(attention_scores, len(values))
        indices = np.argsort(-scores, kind="stable")[:count]
        return values[indices]
    if method == "cosine":
        return _cosine(values, count, iterations)
    return _clustering(values, count)


def compress_document(
    vectors,
    method="full",
    max_vectors=64,
    attention_scores=None,
    visual_mask=None,
    prompt_policy="include",
    iterations=12,
    seed=0,
):
    values = _vectors(vectors)
    if prompt_policy not in PROMPT_POLICIES:
        raise ValueError(
            f"Unknown prompt_policy {prompt_policy!r}; choose from {PROMPT_POLICIES}"
        )
    if prompt_policy == "include":
        return compress_vectors(
            values, method, max_vectors, attention_scores, seed, iterations
        )
    if visual_mask is None:
        raise ValueError("visual_mask is required for prompt_policy='preserve'")
    mask = np.asarray(visual_mask)
    if mask.dtype.kind != "b" or mask.shape != (len(values),):
        raise ValueError("visual_mask must be a boolean array aligned with vectors")
    count = _positive_integer(max_vectors, "max_vectors")
    if method not in METHODS:
        raise ValueError(
            f"Unknown compression method {method!r}; choose from {METHODS}"
        )
    if method == "full" or len(values) <= count:
        return values
    prompt_count = int(np.count_nonzero(~mask))
    if not np.any(mask):
        raise ValueError("visual_mask contains no visual vectors to compress")
    visual_budget = count - prompt_count
    if visual_budget <= 0:
        raise ValueError(
            "max_vectors must leave at least one visual slot after preserved prompt vectors"
        )
    scores = attention_scores
    if scores is not None:
        scores = np.asarray(scores)
        if scores.shape in ((len(values),), (len(values), 1)):
            scores = scores[mask]
    compressed = compress_vectors(
        values[mask], method, visual_budget, scores, seed, iterations
    )
    return np.concatenate((values[~mask], compressed), axis=0)
