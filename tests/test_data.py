import json

import pytest

from src.config import MAX_LENGTH, SYSTEM_PROMPT
from src.data import (
    add_token_lengths,
    deduplicate_examples,
    deduplicate_tools,
    filter_by_length,
    is_valid,
    parse_example,
    remove_conflicting_inputs,
    split_examples,
    to_chat,
    validate_splits,
)


def tool(name="lookup", parameter="city"):
    return {
        "name": name,
        "description": "Rechercher une ville",
        "parameters": {parameter: {"type": "string"}},
    }


def call(name="lookup", **arguments):
    return {"name": name, "arguments": arguments}


def example(example_id=7, query=" Paris? "):
    return {
        "id": example_id,
        "query": query,
        "tools": [tool()],
        "answers": [call(city="Paris")],
    }


def test_parse_example_preserves_id_and_content():
    expected = example(example_id="007")
    row = {
        **expected,
        "tools": json.dumps(expected["tools"]),
        "answers": json.dumps(expected["answers"]),
    }
    assert parse_example(row) == expected
    assert is_valid(parse_example(row))


@pytest.mark.parametrize("value", ['[', '[NaN]', '[Infinity]', '[1e400]', None])
@pytest.mark.parametrize("field", ["tools", "answers"])
def test_parse_example_rejects_invalid_json(field, value):
    row = {**example(), "tools": "[]", "answers": "[]"}
    row[field] = value
    with pytest.raises((ValueError, TypeError)):
        parse_example(row)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("query", " "),
        ("query", None),
        ("tools", {}),
        ("tools", []),
        ("tools", [None]),
        ("tools", [{**tool(), "name": ""}]),
        ("tools", [{**tool(), "description": None}]),
        ("tools", [{**tool(), "parameters": {"city": "string"}}]),
        ("answers", {}),
        ("answers", []),
        ("answers", [None]),
        ("answers", [call("")]),
        ("answers", [{"name": "lookup", "arguments": []}]),
    ],
)
def test_structural_validation(field, value):
    assert not is_valid({**example(), field: value})


def test_unknown_tool_reference():
    assert not is_valid({**example(), "answers": [call("missing", city="Paris")]})


def test_unknown_argument_names():
    assert not is_valid({**example(), "answers": [call(city="Paris", country="France")]})


def test_multiple_definitions_with_same_name_use_individual_schemas():
    row = {**example(), "tools": [tool(), tool(parameter="zip_code")]}
    assert is_valid({**row, "answers": [call(city="Paris"), call(zip_code=75001)]})
    assert not is_valid({**row, "answers": [call(city="Paris", zip_code=75001)]})
    assert is_valid({**row, "answers": [call()]})


def test_exact_tool_deduplication_preserves_order_and_conflicting_definitions():
    first = tool()
    same = dict(reversed(list(first.items())))
    conflicting = {**first, "description": "Another description"}
    result = deduplicate_tools([first, conflicting, same, conflicting])
    assert result == [first, conflicting]
    assert result[0] is first


def test_canonical_example_deduplication_keeps_first_and_ignores_order():
    first = {
        **example(),
        "tools": [tool(), tool("weather")],
        "answers": [call(city={"name": "Paris", "code": 75}), call("weather", city="Paris")],
    }
    duplicate = {
        **first,
        "id": 8,
        "query": first["query"].strip(),
        "tools": first["tools"][::-1],
        "answers": [first["answers"][1], call(city={"code": 75, "name": "Paris"})],
    }
    different_query = {**first, "id": 9, "query": "Lyon?"}
    assert deduplicate_examples([first, duplicate, different_query]) == [first, different_query]


def test_conflicting_reference_removal_excludes_entire_input_group():
    first = example()
    conflict = {**first, "id": 8, "query": "Paris?", "answers": [call(city="Lyon")]}
    other_tools = {**first, "id": 9, "tools": [tool(), tool("weather")]}
    assert remove_conflicting_inputs([first, conflict, other_tools]) == [other_tools]


def test_repeated_identical_calls_preserve_multiplicity():
    first = example()
    repeated = {**first, "id": 8, "answers": first["answers"] * 2}
    assert deduplicate_examples([first, repeated]) == [first, repeated]
    assert remove_conflicting_inputs([first, repeated]) == []
    assert json.loads(to_chat(repeated)["completion"][0]["content"]) == repeated["answers"]


def test_conversation_format_preserves_unicode_whitespace_and_id():
    row = {**example(), "answers": [call(city="Montréal")]}
    assert to_chat(row) == {
        "id": row["id"],
        "prompt": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT + json.dumps(row["tools"], ensure_ascii=False),
            },
            {"role": "user", "content": row["query"]},
        ],
        "completion": [
            {
                "role": "assistant",
                "content": '[{"name": "lookup", "arguments": {"city": "Montréal"}}]',
            },
        ],
    }


def test_token_lengths_use_chat_template_and_filter_without_truncating():
    class Tokenizer:
        def apply_chat_template(self, chats, *, tokenize, add_generation_prompt):
            assert not tokenize
            assert len(chats) == 1
            assert len(chats[0]) == (2 if add_generation_prompt else 3)
            query = chats[0][1]["content"]
            return ["p" if add_generation_prompt else "x" * int(query)]

        def __call__(self, texts, **options):
            assert options == {
                "add_special_tokens": False,
                "truncation": False,
                "padding": False,
                "return_length": True,
                "return_attention_mask": False,
            }
            return {"length": list(map(len, texts))}

    boundary, too_long = [
        to_chat(example(i, str(length))) for i, length in enumerate([MAX_LENGTH, MAX_LENGTH + 1])
    ]
    measured = add_token_lengths([boundary, too_long], Tokenizer(), batch_size=1)
    assert boundary["prompt_tokens"] == 1
    assert boundary["completion_tokens"] == MAX_LENGTH - 1
    assert boundary["total_tokens"] == MAX_LENGTH
    assert too_long["total_tokens"] == MAX_LENGTH + 1
    assert filter_by_length(measured) == [boundary]


def test_seeded_group_aware_split_is_deterministic():
    rows = [
        to_chat(example(i, query))
        for i, query in enumerate([" a", "b", "c", "a ", "d", "e", "f", "g"])
    ]
    options = {"n_train": 2, "n_val": 1, "n_test": 1, "seed": 42}
    splits = split_examples(rows, **options)
    assert splits == split_examples(rows, **options)
    assert {name: [row["id"] for row in split] for name, split in splits.items()} == {
        "test": [1],
        "validation": [4],
        "train": [5, 2],
        "reserve": [7, 0, 3, 6],
    }
    validate_splits(splits, rows)


def test_split_fails_when_a_target_cannot_be_filled():
    rows = [to_chat(example(i)) for i in range(2)]
    with pytest.raises(ValueError, match="Could not fill test"):
        split_examples(rows, n_train=0, n_val=0, n_test=1)


@pytest.mark.parametrize(
    ("reserve_index", "expected_indices", "error"),
    [
        (1, (0, 1), None),
        (0, (0, 1), "Duplicate example ID"),
        (2, (0, 2), "Query overlap between train and reserve"),
        (None, (0, 1), "coverage"),
        (1, (0,), "coverage"),
        (1, (0, 1, 1), "Duplicate example IDs in eligible input"),
    ],
)
def test_split_integrity(reserve_index, expected_indices, error):
    rows = [to_chat(example(i, query)) for i, query in enumerate([" a", "b", "a "])]
    splits = {
        "train": [rows[0]],
        "reserve": [] if reserve_index is None else [rows[reserve_index]],
    }
    expected = [rows[i] for i in expected_indices]
    if error is None:
        validate_splits(splits, expected)
    else:
        with pytest.raises(ValueError, match=error):
            validate_splits(splits, expected)
