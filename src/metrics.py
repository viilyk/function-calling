"""Metrics for raw model output and parsed reference calls."""

import json
import re
from collections import Counter, defaultdict

from src.data import _parse_json_float, _reject_json_constant, canonical_json, is_valid_call

_CALL_FIELDS = {"name", "arguments"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def parse_json(text):
    """Parse JSON using the data pipeline's finite-float representation.

    JSON null returns None. Parse failures raise an exception.
    """
    if not isinstance(text, str):
        raise TypeError("Expected JSON text")
    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_json_constant,
        parse_float=_parse_json_float,
    )


def is_valid_output(value):
    """Check that the parsed output is a list of calls with exactly two fields."""
    return isinstance(value, list) and all(
        is_valid_call(call) and call.keys() == _CALL_FIELDS for call in value
    )


def _tool_diagnostics(calls, tools):
    schemas = defaultdict(list)
    for tool in tools:
        schemas[tool["name"]].append(set(tool["parameters"]))

    unknown_tool = False
    unknown_argument = False
    for call in calls:
        definitions = schemas.get(call["name"])
        if definitions is None:
            unknown_tool = True
        elif not any(call["arguments"].keys() <= parameters for parameters in definitions):
            unknown_argument = True

    if unknown_tool and not unknown_argument:
        return True, None
    return unknown_tool, unknown_argument


def score_example(prediction, reference, *, tools=None):
    """Score one prediction against a parsed list of reference calls.

    Call count is available for well-formed outputs. Tool diagnostics require
    tool definitions. An unknown tool leaves argument validity undetermined
    unless another call with a known tool has an unknown argument.
    """
    if not is_valid_output(reference):
        raise ValueError("Expected a valid list of reference calls")

    result = dict.fromkeys(("json_valid", "format_valid", "name_correct", "exact_match"), 0)
    result.update(call_count_correct=None, unknown_tool=None, unknown_argument=None)
    try:
        calls = parse_json(prediction)
    except (TypeError, ValueError, RecursionError):
        return result

    result["json_valid"] = 1
    if not is_valid_output(calls):
        return result

    result["format_valid"] = 1
    result["name_correct"] = int(
        {call["name"] for call in calls} == {call["name"] for call in reference}
    )
    result["exact_match"] = int(
        Counter(map(canonical_json, calls)) == Counter(map(canonical_json, reference))
    )
    result["call_count_correct"] = len(calls) == len(reference)
    if tools is not None:
        result["unknown_tool"], result["unknown_argument"] = _tool_diagnostics(calls, tools)
    return result


def _extract_reference_calls(text):
    if not isinstance(text, str):
        return None

    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        # The reference retries with the span from the first "[" to the last "]".
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start:end + 1])
        except (ValueError, RecursionError):
            return None
    return parsed if isinstance(parsed, list) else [parsed]


def _reference_call_set(calls):
    return {
        (call.get("name"), json.dumps(call.get("arguments", {}), sort_keys=True))
        if isinstance(call, dict) else None
        for call in calls
    }


def score_reference_compatible(prediction, reference):
    """Reproduce scoring.py's permissive extraction and set comparisons.

    This includes wrapping a standalone JSON value, defaulting missing
    arguments to an empty object, and ignoring extra call fields. Non-string
    predictions get zero scores. Unhashable names or serialization errors
    keep the JSON-validity result and receive zero match scores.
    """
    calls = _extract_reference_calls(prediction)
    result = {"json_valid": int(calls is not None), "name_correct": 0, "exact_match": 0}
    if calls is None:
        return result

    try:
        names = {call.get("name") for call in calls if isinstance(call, dict)}
        reference_names = {call["name"] for call in reference}
        exact_match = _reference_call_set(calls) == _reference_call_set(reference)
    except (TypeError, ValueError, RecursionError):
        return result

    result.update(name_correct=int(names == reference_names), exact_match=int(exact_match))
    return result


def aggregate_metrics(scores):
    """Average each supplied metric over its known values and count all examples.

    A metric observed only as None has a None mean. Empty input returns only
    the example count. Aggregate strict and reference-compatible scores separately.
    """
    totals = Counter()
    counts = Counter()
    n_examples = 0
    for score in scores:
        n_examples += 1
        for metric, value in score.items():
            totals.setdefault(metric, 0)
            if value is not None:
                totals[metric] += value
                counts[metric] += 1

    means = {
        metric: total / counts[metric] if counts[metric] else None
        for metric, total in totals.items()
    }
    return {"n_examples": n_examples, **means}
