import math
import time
import uuid

from .fusion import reciprocal_rank_fusion
from .retrieval import result_identity


def _names(value, entries, model_types, *, allow_empty=False):
    minimum = 0 if allow_empty else 1
    if (
        not isinstance(value, list)
        or not minimum <= len(value) <= 64
        or any(
            not isinstance(name, str) or not name.strip() or len(name) > 256
            for name in value
        )
        or len(set(value)) != len(value)
    ):
        raise ValueError(
            f"Progressive index names must be a list of {minimum} to 64 unique nonempty names"
        )
    for name in value:
        if name not in entries or entries[name].get("enabled", True) is not True:
            raise ValueError(f"Unknown or disabled progressive index: {name}")
        if entries[name]["model"] not in model_types:
            raise ValueError(f"Progressive index has the wrong modality: {name}")
    return list(value)


def _plan(runtime):
    plan = runtime.config.get("progressive")
    if not isinstance(plan, dict):
        raise ValueError("A progressive retrieval plan is required")
    entries = {entry["name"]: entry for entry in runtime.entries}
    text = _names(plan.get("text_indexes"), entries, {"colbert"}, allow_empty=True)
    stages = plan.get("visual_stages")
    if (
        not isinstance(stages, list)
        or len(stages) != 3
        or any(not isinstance(stage, dict) for stage in stages)
        or any(type(stage.get("k")) is not int for stage in stages)
        or [stage.get("k") for stage in stages] != [32, 64, 128]
    ):
        raise ValueError("Progressive visual stages must be ordered K32, K64, K128")
    normalized = []
    used = set(text)
    for stage in stages:
        names = _names(stage.get("index_names"), entries, {"colpali", "colqwen2"})
        if used.intersection(names):
            raise ValueError("Progressive stages must use distinct index names")
        used.update(names)
        item = {"k": stage["k"], "index_names": names}
        if "min_score_gap" in stage:
            gap = stage["min_score_gap"]
            if stage["k"] == 128 or type(gap) not in (int, float) or not 0 < gap <= 1:
                raise ValueError(
                    "min_score_gap must be in (0, 1] and is only allowed at K32 or K64"
                )
            item["min_score_gap"] = gap
        normalized.append(item)
    budget = plan.get("time_budget_ms", 30000)
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or not 0 < budget <= 300000
    ):
        raise ValueError(
            "progressive.time_budget_ms must be positive and at most 300000"
        )
    return plan, text, normalized, entries, float(budget)


def _visual_budget(runtime, names, entries, k):
    for name in names:
        index, _ = runtime._index(entries[name])
        store = index.store
        compression = store.metadata.get("compression", {})
        if (
            compression.get("enabled") is not True
            or compression.get("method") not in {"cosine", "clustering", "attention"}
            or compression.get("max_vectors") != k
            or any(length > k for length in store.lengths)
        ):
            raise ValueError(
                f"Visual index {name} is not a valid compressed K{k} store"
            )


def _visual_margin(hits, leader):
    first = hits[0]
    if result_identity(first, "page") != leader:
        return None
    runner_up = next(
        (hit for hit in hits[1:] if result_identity(hit, "page") != leader), None
    )
    if runner_up is None:
        return None
    top_score, next_score = first.get("score"), runner_up.get("score")
    if any(
        type(score) not in (int, float) or not math.isfinite(score)
        for score in (top_score, next_score)
    ):
        return None
    if top_score <= 0 or next_score > top_score:
        return None
    margin = (top_score - next_score) / max(top_score, abs(next_score))
    return margin if math.isfinite(margin) else None


def assess_score_margin(results, rankings, text_names, visual_names, threshold):
    margins = {}
    complete = bool(results) and all(
        rankings.get(name) for name in [*text_names, *visual_names]
    )
    if complete and type(results[0].get("metadata", {}).get("pageStart")) is int:
        leader = result_identity(results[0], "page")
        margins = {
            name: _visual_margin(rankings[name], leader) for name in visual_names
        }
    return {
        "threshold": threshold,
        "relative_margins": margins,
        "passed": bool(margins)
        and all(
            margin is not None and margin > threshold for margin in margins.values()
        ),
    }


def search_progressive(
    runtime,
    query,
    top_k=10,
    scope=None,
    unit=None,
    query_session=None,
    *,
    judge=None,
    clock=time.perf_counter,
):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a nonempty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if (runtime.unit if unit is None else unit) != "page":
        raise ValueError("Progressive text and visual fusion requires page units")
    plan, text_names, visual_stages, entries, budget_ms = _plan(runtime)
    started = clock()
    deadline = started + budget_ms / 1000
    session = query_session if query_session is not None else uuid.uuid4().hex
    requirements, diagnostics, traces = [], [], []
    totals = {
        "query_encoding_ms": 0.0,
        "search_ms": 0.0,
        "encoded_query_count": 0,
        "cached_query_count": 0,
    }
    judge_ms = 0.0
    judge_invocations = 0
    settings = plan.get("sufficiency", {"mode": "none"})
    if not isinstance(settings, dict) or settings.get("mode", "none") not in {
        "none",
        "evidence",
    }:
        raise ValueError("Progressive sufficiency mode must be none or evidence")
    mode = settings.get("mode", "none")
    score_gating = any("min_score_gap" in stage for stage in visual_stages)
    if score_gating:
        if mode == "evidence":
            raise ValueError("Use min_score_gap or the evidence API judge, not both")
        mode = "score_margin"
        judge = None
    if judge is None and mode == "evidence":
        from .judge import EvidenceJudge

        try:
            judge = EvidenceJudge(settings, runtime.base_path, runtime.source_root)
        except Exception as error:
            diagnostics.append(
                {
                    "stage": "judge_configuration",
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )

    def retrieve(names):
        response = runtime.search(
            query,
            top_k=top_k,
            unit="page",
            scope=scope,
            index_names=names,
            query_session=session,
        )
        for key in totals:
            totals[key] += response.get("statistics", {}).get(key, 0)
        diagnostics.extend(response.get("diagnostics", []))
        return response["by_method"]

    text_rankings = {}
    if text_names:
        try:
            text_rankings = retrieve(text_names)
        except Exception as error:
            diagnostics.append(
                {
                    "stage": "text_search",
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )
    rankings = dict(text_rankings)
    results = reciprocal_rank_fusion(
        rankings, top_k=top_k, unit="page", rank_constant=runtime.rank_constant
    )
    selected_k = None
    stop_reason = "max_k"
    requirements_attempted = False
    unassessed = (
        ["question-not-assessed"]
        if judge is not None or settings.get("mode") == "evidence"
        else []
    )
    sufficiency = {
        "sufficient": False,
        "requirements": [],
        "unresolved": unassessed,
    }
    for stage in visual_stages:
        if clock() >= deadline:
            stop_reason = "time_budget"
            break
        k = stage["k"]
        tick = clock()
        try:
            _visual_budget(runtime, stage["index_names"], entries, k)
            visual_rankings = retrieve(stage["index_names"])
            rankings = {**text_rankings, **visual_rankings}
            results = reciprocal_rank_fusion(
                rankings, top_k=top_k, unit="page", rank_constant=runtime.rank_constant
            )
            selected_k = k
        except Exception as error:
            diagnostic = {
                "stage": "visual_search",
                "k": k,
                "type": type(error).__name__,
                "message": str(error),
            }
            diagnostics.append(diagnostic)
            traces.append({"k": k, "ok": False, "error": diagnostic})
            if k == 128:
                stop_reason = "visual_unavailable"
            continue
        trace = {
            "k": k,
            "ok": True,
            "retrieval_ms": (clock() - tick) * 1000,
            "result_ids": [row["id"] for row in results],
        }
        if judge is not None and not requirements_attempted:
            tick = clock()
            remaining = deadline - tick
            if remaining > 0:
                requirements_attempted = True
                try:
                    judge_invocations += 1
                    requirements = judge.requirements(query, timeout_seconds=remaining)
                except Exception as error:
                    diagnostics.append(
                        {
                            "stage": "requirements",
                            "type": type(error).__name__,
                            "message": str(error),
                        }
                    )
                elapsed = (clock() - tick) * 1000
                judge_ms += elapsed
                trace["requirements_ms"] = elapsed
        sufficiency = {
            "sufficient": False,
            "requirements": [],
            "unresolved": [row["id"] for row in requirements] or unassessed,
        }
        if judge is not None and requirements:
            tick = clock()
            remaining = deadline - tick
            if remaining > 0:
                try:
                    judge_invocations += 1
                    assessed = judge.assess(
                        query, requirements, results, timeout_seconds=remaining
                    )
                    if clock() >= deadline:
                        trace["late_sufficiency"] = assessed
                        diagnostics.append(
                            {
                                "stage": "evidence_judge",
                                "k": k,
                                "type": "TimeoutError",
                                "message": "Evidence assessment completed after the time budget",
                            }
                        )
                    else:
                        sufficiency = assessed
                except Exception as error:
                    diagnostics.append(
                        {
                            "stage": "evidence_judge",
                            "k": k,
                            "type": type(error).__name__,
                            "message": str(error),
                        }
                    )
                elapsed = (clock() - tick) * 1000
                judge_ms += elapsed
                trace["judge_ms"] = elapsed
        trace["sufficiency"] = sufficiency
        traces.append(trace)
        if sufficiency.get("sufficient") is True:
            stop_reason = "supported"
            break
        if "min_score_gap" in stage and clock() < deadline:
            decision = assess_score_margin(
                results,
                rankings,
                text_names,
                stage["index_names"],
                stage["min_score_gap"],
            )
            trace["score_margin"] = decision
            if decision["passed"]:
                stop_reason = "score_margin"
                break
    if not rankings and not results:
        reason = (
            "Progressive time budget expired before usable retrieval completed: "
            if stop_reason == "time_budget"
            else "All progressive retrieval indexes failed: "
        )
        raise RuntimeError(reason + "; ".join(row["message"] for row in diagnostics))
    if clock() >= deadline and stop_reason not in {"supported", "score_margin"}:
        stop_reason = "time_budget"
    assessment = {
        "selectedK": selected_k,
        "stopReason": stop_reason,
        "decisionMode": mode,
        "sufficient": sufficiency.get("sufficient") is True,
        "requirements": requirements,
        "unresolved": sufficiency.get("unresolved", []),
        "assessments": sufficiency.get("requirements", []),
    }
    results = [
        {
            **row,
            "metadata": {
                **row.get("metadata", {}),
                "progressiveAssessment": assessment,
            },
        }
        for row in results
    ]
    return {
        "results": results,
        "by_method": rankings,
        "diagnostics": diagnostics,
        "stages": traces,
        "requirements": requirements,
        "requirements_report": getattr(judge, "last_requirements_report", None)
        if requirements_attempted
        else None,
        "sufficiency": sufficiency,
        "statistics": {
            **totals,
            "total_ms": (clock() - started) * 1000,
            "judge_ms": judge_ms,
            "judge_invocations": judge_invocations,
            "query_encoding_included": True,
            "query_cache_scope": "session",
            "unit": "page",
            "selected_k": selected_k,
            "stop_reason": stop_reason,
            "stages_executed": len(traces),
            "scoring": "reciprocal_rank_fusion",
        },
    }
