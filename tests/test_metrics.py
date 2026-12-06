import json

import pytest

from src.metrics import aggregate_metrics, parse_json, score_example, score_reference_compatible


def call(name="lookup", **arguments):
    return {"name": name, "arguments": arguments}


def score(calls, reference, **kwargs):
    return score_example(json.dumps(calls), reference, **kwargs)


def test_correct_prediction():
    calls = [call(city="Paris")]
    assert score(calls, calls) == {
        "json_valid": 1,
        "format_valid": 1,
        "name_correct": 1,
        "exact_match": 1,
        "call_count_correct": True,
        "unknown_tool": None,
        "unknown_argument": None,
    }


@pytest.mark.parametrize(
    ("prediction", "reference", "name_correct", "exact_match", "count_correct"),
    [
        ([call("wrong", x=1)], [call(x=1)], 0, 0, True),
        ([call(x=2)], [call(x=1)], 1, 0, True),
        ([call(x=True)], [call(x=1)], 1, 0, True),
        ([call()], [call(x=None)], 1, 0, True),
        ([call(x=None)], [call(x=None)], 1, 1, True),
        ([call(x={"b": 2, "a": 1}, y=3)], [call(y=3, x={"a": 1, "b": 2})], 1, 1, True),
        ([call("b", y=2), call("a", x=1)], [call("a", x=1), call("b", y=2)], 1, 1, True),
        ([call(x=1)] * 2, [call(x=1)], 1, 0, False),
        ([call(x=1)], [call(x=1)] * 2, 1, 0, False),
        ([call(x=1)] * 2, [call(x=1)] * 2, 1, 1, True),
        ([call(x=[2, 1])], [call(x=[1, 2])], 1, 0, True),
        ([], [], 1, 1, True),
        ([], [call()], 0, 0, False),
    ],
)
def test_matching(prediction, reference, name_correct, exact_match, count_correct):
    result = score(prediction, reference)
    assert result["json_valid"] == result["format_valid"] == 1
    assert result["name_correct"] == name_correct
    assert result["exact_match"] == exact_match
    assert result["call_count_correct"] is count_correct


@pytest.mark.parametrize(
    "prediction",
    [
        "not JSON",
        '```json\n[]\n```',
        "[] []",
        '[{"name":"lookup","arguments":{"x":NaN}}]',
        '[{"name":"lookup","arguments":{"x":Infinity}}]',
        '[{"name":"lookup","arguments":{"x":-Infinity}}]',
        '[{"name":"lookup","name":"lookup","arguments":{}}]',
        '[{"name":"lookup","arguments":{"nested":{"x":1,"x":2}}}]',
    ],
)
def test_invalid_json(prediction):
    result = score_example(prediction, [])
    assert result["json_valid"] == result["format_valid"] == 0
    assert result["name_correct"] == result["exact_match"] == 0
    assert result["call_count_correct"] is None


@pytest.mark.parametrize(
    "value",
    [
        call(),
        None,
        [None],
        [{"name": "lookup"}],
        [{"arguments": {}}],
        [{**call(), "extra": True}],
        [call("")],
        [call(" ")],
        [{"name": 1, "arguments": {}}],
        [{"name": "lookup", "arguments": None}],
        [{"name": "lookup", "arguments": []}],
    ],
)
def test_valid_json_with_invalid_call_format(value):
    result = score(value, [], tools=[])
    assert result["json_valid"] == 1
    assert result["format_valid"] == result["name_correct"] == result["exact_match"] == 0
    assert result["call_count_correct"] is result["unknown_tool"] is result["unknown_argument"] is None


def test_null_is_distinct_from_parse_failure():
    assert parse_json("null") is None
    with pytest.raises(ValueError):
        parse_json("nul")


@pytest.mark.parametrize(
    "prediction",
    [
        '[{"arguments":{"x":1},"name":"lookup"}]',
        '[{"name":"lookup","arguments":{"x":1}},{"name":"lookup","arguments":{"x":1}}]',
        '{"name":"lookup","arguments":{"x":1},"extra":null}',
        '```json\n[{"name":"lookup","arguments":{"x":1}}]\n```',
        'Here are the calls: [{"name":"lookup","arguments":{"x":1}}].',
    ],
)
def test_reference_compatible_extraction_and_matching(prediction):
    reference = [call(x=1)]
    assert score_reference_compatible(prediction, reference) == {
        "json_valid": 1, "name_correct": 1, "exact_match": 1,
    }


def test_reference_compatible_missing_arguments_default_to_empty():
    assert score_reference_compatible('[{"name":"lookup"}]', [call()])["exact_match"] == 1


@pytest.mark.parametrize(
    ("prediction", "json_valid"),
    [
        ("unparseable", 0),
        (None, 0),
        ("null", 1),
        ('[{"name":[],"arguments":{}}]', 1),
        ('[{"name":{},"arguments":{}}]', 1),
    ],
)
def test_reference_compatible_malformed_predictions_are_safe(prediction, json_valid):
    assert score_reference_compatible(prediction, [call()]) == {
        "json_valid": json_valid, "name_correct": 0, "exact_match": 0,
    }


@pytest.mark.parametrize(
    ("calls", "unknown_tool", "unknown_argument"),
    [
        ([call(city="Paris")], False, False),
        ([call(zip_code={"unchecked": True})], False, False),
        ([call()], False, False),
        ([], False, False),
        ([call("unknown", x=1)], True, None),
        ([call(country="France")], False, True),
        ([call(city="Paris", zip_code=75001)], False, True),
        ([call("unknown"), call(country="France")], True, True),
    ],
)
def test_tool_diagnostics(calls, unknown_tool, unknown_argument):
    tools = [
        {"name": "lookup", "parameters": {"city": {"required": True}}},
        {"name": "lookup", "parameters": {"zip_code": {"type": "integer"}}},
    ]
    result = score(calls, [], tools=tools)
    assert result["unknown_tool"] is unknown_tool
    assert result["unknown_argument"] is unknown_argument


def test_aggregation_excludes_unavailable_flags_from_their_denominators():
    scores = iter([
        score_example("[]", [], tools=[]),
        score_example("invalid", []),
        score([call()], [], tools=[]),
    ])
    assert aggregate_metrics(scores) == {
        "n_examples": 3,
        "json_valid": 2 / 3,
        "format_valid": 2 / 3,
        "name_correct": 1 / 3,
        "exact_match": 1 / 3,
        "call_count_correct": 0.5,
        "unknown_tool": 0.5,
        "unknown_argument": 0.0,
    }
    assert aggregate_metrics([score_example("invalid", [])])["unknown_tool"] is None
    assert aggregate_metrics([]) == {"n_examples": 0}
