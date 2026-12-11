import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite and nonnegative") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def _identifier(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("identity must be a string or integer")
    identity = str(value).strip()
    return identity if identity else None


def _identity_fields(hit: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    metadata = hit.get("metadata")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ValueError("hit metadata must be a mapping")
    fields = [metadata or {}, hit]
    for field in tuple(fields):
        for key in ("original", "original_metadata", "source_metadata"):
            nested = field.get(key)
            if isinstance(nested, Mapping):
                fields.append(nested)
    return fields


def _first_identity(
    fields: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> str | None:
    for field in fields:
        for key in keys:
            identity = _identifier(field.get(key))
            if identity is not None:
                return identity
    return None


def _page_number(
    fields: Sequence[Mapping[str, Any]], keys: Sequence[str], zero_based: bool = False
) -> int | None:
    for field in fields:
        for key in keys:
            value = field.get(key)
            if value is None:
                continue
            if isinstance(value, bool):
                raise ValueError(f"{key} must be an integer page number")
            try:
                number = int(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{key} must be an integer page number") from error
            if str(number) != str(value) and not isinstance(value, int):
                raise ValueError(f"{key} must be an integer page number")
            minimum = 0 if zero_based else 1
            if number < minimum:
                raise ValueError(f"{key} must be at least {minimum}")
            return number + 1 if zero_based else number
    return None


def _canonical_unit(unit: str) -> str:
    canonical = "document" if unit == "doc" else unit
    if canonical not in ("item", "document", "page"):
        raise ValueError("unit must be item, document, or page")
    return canonical


def _hit_identity(hit: Mapping[str, Any], unit: str) -> str:
    fields = _identity_fields(hit)
    document_keys = ("doc_id", "document_id", "original_doc_id", "original_document_id")
    if unit == "document":
        identity = _first_identity(fields, document_keys)
        if identity is not None:
            return identity
    if unit == "page":
        identity = _first_identity(fields, ("page_id", "original_page_id"))
        if identity is not None:
            return identity
        start = _page_number(
            fields,
            (
                "page_number_1based",
                "pageStart",
                "page_start",
                "original_page_number_1based",
            ),
        )
        if start is None:
            start = _page_number(
                fields, ("pdf_page_index", "page_number_in_doc"), zero_based=True
            )
        if start is not None:
            end = _page_number(fields, ("pageEnd", "page_end"))
            if end is None:
                end = start
            if end < start:
                raise ValueError("pageEnd must be at least pageStart")
            source = _first_identity([hit], ("source",))
            if source is None:
                source = _first_identity(
                    fields, ("source_path", "pdf_path", *document_keys, "id")
                )
            if source is None:
                raise ValueError("page hit requires a source, document identity, or id")
            return (
                f"{source}#page={start}"
                if end == start
                else f"{source}#pages={start}-{end}"
            )
    identity = _first_identity([hit], ("id",))
    if identity is None:
        raise ValueError(f"{unit} hit requires an id")
    return identity


def ranked_ids(
    hits: Sequence[Mapping[str, Any]], unit: str = "item", k: int | None = None
) -> list[str]:
    canonical = _canonical_unit(unit)
    if k is not None:
        _positive_integer(k, "k")
    seen: set[str] = set()
    identities: list[str] = []
    for hit in hits:
        if not isinstance(hit, Mapping):
            raise ValueError("ranked hits must be mappings")
        identity = _hit_identity(hit, canonical)
        if identity in seen:
            continue
        seen.add(identity)
        identities.append(identity)
        if k is not None and len(identities) >= k:
            break
    return identities


def _normalized_qrels(
    qrels: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    normalized: dict[str, dict[str, float]] = {}
    for query_id, judgments in qrels.items():
        qid = _identifier(query_id)
        if qid is None:
            raise ValueError("qrels query IDs must be nonempty")
        values = normalized.setdefault(qid, {})
        for document_id, relevance in judgments.items():
            identity = _identifier(document_id)
            if identity is None:
                raise ValueError(f"qrels document IDs must be nonempty for query {qid}")
            grade = _nonnegative_number(relevance, f"relevance for {qid}/{identity}")
            values[identity] = max(values.get(identity, 0), grade)
    return normalized


def _metrics(
    identities: Sequence[str], judgments: Mapping[str, float], k: int, gain_method: str
) -> dict[str, float]:
    relevant = {identity for identity, grade in judgments.items() if grade > 0}
    retrieved = identities[:k]
    recall = len(relevant.intersection(retrieved)) / len(relevant) if relevant else 0.0
    first_rank = next(
        (rank for rank, identity in enumerate(retrieved, 1) if identity in relevant),
        None,
    )
    reciprocal_rank = 1 / first_rank if first_rank is not None else 0.0
    largest_grade = max(judgments.values(), default=0)
    scaled_floor = math.exp2(-largest_grade)

    def gain(grade: float) -> float:
        if gain_method == "linear":
            return grade / largest_grade if largest_grade > 0 else 0.0
        return math.exp2(grade - largest_grade) - scaled_floor if grade > 0 else 0.0

    dcg = sum(
        gain(judgments.get(identity, 0)) / math.log2(rank + 1)
        for rank, identity in enumerate(retrieved, 1)
    )
    ideal = sorted((grade for grade in judgments.values() if grade > 0), reverse=True)[
        :k
    ]
    ideal_dcg = sum(
        gain(grade) / math.log2(rank + 1) for rank, grade in enumerate(ideal, 1)
    )
    return {
        f"recall_at_{k}": recall,
        f"ndcg_at_{k}": dcg / ideal_dcg if ideal_dcg > 0 else 0.0,
        f"mrr_at_{k}": reciprocal_rank,
    }


def _percentile95(values: Sequence[float], method: str) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if method == "nearest_rank":
        return ordered[math.ceil(0.95 * len(ordered)) - 1]
    position = 0.95 * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def evaluate_rankings(
    rankings: dict[str, list[dict]],
    qrels: dict[str, dict[str, float]],
    k: int = 10,
    latencies_ms: dict[str, float] | None = None,
    unit: str = "item",
    *,
    gain: str = "linear",
    percentile_method: str = "nearest_rank",
) -> dict:
    _positive_integer(k, "k")
    canonical = _canonical_unit(unit)
    if gain not in ("linear", "exponential"):
        raise ValueError("gain must be linear or exponential")
    if percentile_method not in ("nearest_rank", "linear"):
        raise ValueError("percentile_method must be nearest_rank or linear")
    judgments_by_query = _normalized_qrels(qrels)
    rankings_by_query = {str(query_id): hits for query_id, hits in rankings.items()}
    timing_by_query = {
        str(query_id): latency for query_id, latency in (latencies_ms or {}).items()
    }
    per_query: dict[str, dict[str, Any]] = {}
    measured_latencies: list[float] = []
    for query_id, judgments in judgments_by_query.items():
        identities = ranked_ids(rankings_by_query.get(query_id, []), canonical)
        positions = {identity: rank for rank, identity in enumerate(identities, 1)}
        relevant_ranks = {
            identity: positions.get(identity)
            for identity, grade in judgments.items()
            if grade > 0
        }
        found_ranks = [rank for rank in relevant_ranks.values() if rank is not None]
        metrics = _metrics(identities, judgments, k, gain)
        if k != 10:
            metrics.update(_metrics(identities, judgments, 10, gain))
        metrics.update(
            {
                f"{name}_at_k": metrics[f"{name}_at_{k}"]
                for name in ("recall", "ndcg", "mrr")
            }
        )
        latency = None
        if query_id in timing_by_query:
            latency = _nonnegative_number(
                timing_by_query[query_id], f"latency for {query_id}"
            )
            measured_latencies.append(latency)
        per_query[query_id] = {
            **metrics,
            "ranked_ids": identities[:k],
            "relevant_count": len(relevant_ranks),
            "retrieved_relevant_ids": [
                identity
                for identity in identities[:k]
                if judgments.get(identity, 0) > 0
            ],
            "first_relevant_rank": min(found_ranks) if found_ranks else None,
            "relevant_ranks": relevant_ranks,
            "latency_ms": latency,
        }
    cutoffs = {k, 10}
    metric_keys = [
        f"{name}_at_{cutoff}"
        for cutoff in sorted(cutoffs)
        for name in ("recall", "ndcg", "mrr")
    ]
    aggregate = {
        key: sum(query[key] for query in per_query.values()) / len(per_query)
        if per_query
        else 0.0
        for key in metric_keys
    }
    aggregate.update(
        {
            f"{name}_at_k": aggregate[f"{name}_at_{k}"]
            for name in ("recall", "ndcg", "mrr")
        }
    )
    aggregate["p95_latency_ms"] = _percentile95(measured_latencies, percentile_method)
    aggregate["latency_query_count"] = len(measured_latencies)
    return {
        "k": k,
        "unit": canonical,
        "metric_protocol": {"ndcg_gain": gain, "latency_percentile": percentile_method},
        "aggregate": aggregate,
        "per_query": per_query,
        "coverage": {
            "qrels_queries": len(judgments_by_query),
            "ranked_queries": sum(
                query_id in rankings_by_query for query_id in judgments_by_query
            ),
            "nonempty_queries": sum(
                bool(rankings_by_query.get(query_id)) for query_id in judgments_by_query
            ),
            "missing_queries": sorted(set(judgments_by_query) - set(rankings_by_query)),
            "extra_ranking_queries": sorted(
                set(rankings_by_query) - set(judgments_by_query)
            ),
        },
    }


def compare_runs(
    baseline: dict[str, list[dict]],
    run: dict[str, list[dict]],
    qrels: dict[str, dict[str, float]],
    k: int = 10,
    unit: str = "item",
) -> dict:
    _positive_integer(k, "k")
    canonical = _canonical_unit(unit)
    normalized = _normalized_qrels(qrels)
    baseline_by_query = {str(query_id): hits for query_id, hits in baseline.items()}
    run_by_query = {str(query_id): hits for query_id, hits in run.items()}
    recovered: list[str] = []
    lost: list[str] = []
    per_query = {}
    new_items = 0
    lost_items = 0
    for query_id, judgments in normalized.items():
        relevant = {identity for identity, grade in judgments.items() if grade > 0}
        before = relevant.intersection(
            ranked_ids(baseline_by_query.get(query_id, []), canonical, k)
        )
        after = relevant.intersection(
            ranked_ids(run_by_query.get(query_id, []), canonical, k)
        )
        if after and not before:
            recovered.append(query_id)
        if before and not after:
            lost.append(query_id)
        new_ids = sorted(after - before)
        lost_ids = sorted(before - after)
        new_items += len(new_ids)
        lost_items += len(lost_ids)
        per_query[query_id] = {
            "baseline_relevant_ids": sorted(before),
            "run_relevant_ids": sorted(after),
            "new_relevant_ids": new_ids,
            "lost_relevant_ids": lost_ids,
        }
    return {
        "k": k,
        "unit": canonical,
        "query_count": len(normalized),
        "recovered_query_count": len(recovered),
        "lost_query_count": len(lost),
        "recovered_query_ids": sorted(recovered),
        "lost_query_ids": sorted(lost),
        "new_relevant_item_count": new_items,
        "lost_relevant_item_count": lost_items,
        "per_query": per_query,
    }


def load_qrels(path: str | Path) -> dict[str, dict[str, float]]:
    source = Path(path)
    qrels: dict[str, dict[str, float]] = {}
    first_record = True
    with source.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            columns = line.split()
            if (
                first_record
                and columns[0].lower().replace("_", "-")
                in ("query-id", "qid", "queryid")
                and columns[-1].lower()
                in ("score", "relevance", "rel", "label", "rating")
            ):
                first_record = False
                continue
            first_record = False
            if len(columns) == 3:
                query_id, identity, raw_grade = columns
            elif len(columns) == 4:
                query_id, _, identity, raw_grade = columns
            else:
                raise ValueError(
                    f"{source}:{line_number}: qrels require three columns or four TREC columns"
                )
            try:
                grade = _nonnegative_number(raw_grade, "relevance")
            except ValueError as error:
                raise ValueError(f"{source}:{line_number}: {error}") from error
            judgments = qrels.setdefault(query_id, {})
            judgments[identity] = max(judgments.get(identity, 0), grade)
    return qrels
