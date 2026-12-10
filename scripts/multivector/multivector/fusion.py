from .retrieval import result_identity


def reciprocal_rank_fusion(rankings, top_k=10, unit="page", rank_constant=60):
    if not isinstance(top_k, int) or top_k < 1 or rank_constant <= 0:
        raise ValueError("top_k and rank_constant must be positive")
    merged = {}
    for method, hits in rankings.items():
        seen = set()
        rank = 0
        for hit in hits:
            key = result_identity(hit, unit)
            if key in seen:
                continue
            seen.add(key)
            rank += 1
            if key not in merged:
                merged[key] = {
                    **hit,
                    "metadata": dict(hit.get("metadata", {})),
                    "score": 0.0,
                }
                merged[key]["metadata"]["fusionRanks"] = {}
            result = merged[key]
            result["score"] += 1.0 / (rank_constant + rank)
            result["metadata"]["fusionRanks"][str(method)] = rank
            if not result.get("content") and hit.get("content"):
                result["content"] = hit["content"]
            for field, value in hit.get("metadata", {}).items():
                result["metadata"].setdefault(field, value)
    return sorted(
        merged.values(), key=lambda h: (-h["score"], result_identity(h, unit))
    )[:top_k]
