import math

from .evaluation import evaluate_rankings


def _queries(values, label):
    if not isinstance(values, dict):
        raise ValueError(f"{label} must be a query mapping")
    normalized = {}
    for key, value in values.items():
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise ValueError(f"{label} query IDs must be strings or integers")
        identity = str(key).strip()
        if not identity or identity in normalized:
            raise ValueError(f"{label} query IDs must be nonempty and unique")
        normalized[identity] = value
    return normalized


def _milliseconds(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be measured numeric milliseconds")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite and nonnegative") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return number


def _response(response, label, adaptive):
    if not isinstance(response, dict) or not isinstance(response.get("results"), list):
        raise ValueError(f"{label} must contain a results array")
    statistics = response.get("statistics")
    if not isinstance(statistics, dict):
        raise ValueError(f"{label} must contain measured statistics")
    total = _milliseconds(statistics.get("total_ms"), f"{label} total_ms")
    if not adaptive:
        return response["results"], total, None, None
    judge = _milliseconds(statistics.get("judge_ms"), f"{label} judge_ms")
    if judge > total:
        raise ValueError(f"{label} total_ms must include judge_ms")
    selected = statistics.get("selected_k", response.get("selectedK"))
    no_visual_result = (
        "selected_k" in statistics
        and selected is None
        and statistics.get("stop_reason")
        in ("time_budget", "visual_unavailable", "max_k")
    )
    if not no_visual_result and (
        type(selected) is not int or selected not in (32, 64, 128)
    ):
        raise ValueError(f"{label} selected_k must be a measured K32, K64 or K128")
    if "selectedK" in response and response["selectedK"] != selected:
        raise ValueError(f"{label} selectedK conflicts with statistics.selected_k")
    return response["results"], total, judge, selected


def evaluate_progressive_runs(adaptive, fixed128, qrels, k=10, unit="page"):
    adaptive = _queries(adaptive, "adaptive")
    fixed128 = _queries(fixed128, "fixed128")
    qrels = _queries(qrels, "qrels")
    if not adaptive or set(adaptive) != set(fixed128):
        raise ValueError(
            "Adaptive and fixed128 runs must have identical nonempty query sets"
        )
    missing = sorted(set(adaptive) - set(qrels))
    if missing:
        raise ValueError(f"Run queries have no qrels coverage: {missing}")
    measured_qrels = {qid: qrels[qid] for qid in adaptive}
    if any(not isinstance(grades, dict) for grades in measured_qrels.values()):
        raise ValueError("Qrels judgments must be mappings")
    rankings = {"adaptive": {}, "fixed128": {}}
    timings = {"adaptive": {}, "fixed128": {}}
    judges, selections = {}, {}
    for qid in adaptive:
        for label, run in (("adaptive", adaptive), ("fixed128", fixed128)):
            hits, total, judge, selected = _response(
                run[qid], f"{label}/{qid}", label == "adaptive"
            )
            rankings[label][qid] = hits
            timings[label][qid] = total
            if label == "adaptive":
                judges[qid], selections[qid] = judge, selected
    reports = {
        label: evaluate_rankings(
            rankings[label], measured_qrels, k=k, latencies_ms=timings[label], unit=unit
        )
        for label in rankings
    }
    false, harmful, per_query = [], [], {}
    lost_count = 0
    early_queries = {
        qid: selections[qid] in (32, 64)
        and adaptive[qid]["statistics"].get("stop_reason")
        not in ("visual_unavailable", "max_k")
        for qid in adaptive
    }
    eligible = sum(early_queries.values())
    for qid in sorted(adaptive):
        early = early_queries[qid]
        after = set(reports["adaptive"]["per_query"][qid]["retrieved_relevant_ids"])
        before = set(reports["fixed128"]["per_query"][qid]["retrieved_relevant_ids"])
        lost = sorted(before - after)
        is_false = early and bool(before) and not after
        is_harmful = early and bool(lost)
        if is_false:
            false.append(qid)
        if is_harmful:
            harmful.append(qid)
            lost_count += len(lost)
        per_query[qid] = {
            "selected_k": selections[qid],
            "stop_reason": adaptive[qid]["statistics"].get("stop_reason"),
            "early": early,
            "false_early_stop": is_false,
            "harmful_early_stop": is_harmful,
            "adaptive_relevant_ids": sorted(after),
            "fixed128_relevant_ids": sorted(before),
            "lost_relevant_ids": lost,
            "adaptive_total_ms": timings["adaptive"][qid],
            "fixed128_total_ms": timings["fixed128"][qid],
            "judge_ms": judges[qid],
        }
    count = len(adaptive)

    def errors(identities):
        return {
            "count": len(identities),
            "query_ids": identities,
            "all_query_denominator": count,
            "eligible_early_denominator": eligible,
            "rate_all_queries": len(identities) / count,
            "rate_eligible_early": len(identities) / eligible if eligible else None,
        }

    canonical = reports["adaptive"]["unit"]
    return {
        **reports,
        "k": k,
        "unit": canonical,
        "query_count": count,
        "eligible_early_query_count": eligible,
        "selected_k_distribution": {
            **{
                str(budget): sum(value == budget for value in selections.values())
                for budget in (32, 64, 128)
            },
            **(
                {"no_visual": sum(value is None for value in selections.values())}
                if any(value is None for value in selections.values())
                else {}
            ),
        },
        "false_early_stop": errors(false),
        "harmful_early_stop": errors(harmful),
        "lost_relevant_unit_count": lost_count,
        "lost_relevant_page_count": lost_count if canonical == "page" else None,
        "p95_total_ms": {
            label: report["aggregate"]["p95_latency_ms"]
            for label, report in reports.items()
        },
        "p95_judge_ms": sorted(judges.values())[math.ceil(0.95 * count) - 1],
        "timing_protocol": {
            "total_ms_scope": "entire request including model/index loading, query encoding and judgments",
            "percentile": "nearest_rank",
            "measured_query_count": count,
        },
        "coverage": {
            "evaluated_queries": count,
            "qrels_queries_available": len(qrels),
            "excluded_qrels_query_ids": sorted(set(qrels) - set(adaptive)),
        },
        "per_query": per_query,
    }
