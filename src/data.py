import json
import math
import random
from collections import defaultdict

from tqdm.auto import tqdm

from src.config import (
    MAX_LENGTH,
    N_TEST,
    N_TRAIN,
    N_VAL,
    SEED,
    SYSTEM_PROMPT,
)


def canonical_json(obj):
    """Serialize a JSON object independently of dictionary key order."""
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_collection(items):
    """Ignore collection order while preserving multiplicity."""
    return tuple(sorted(canonical_json(item) for item in items))


def _reject_json_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _parse_json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"JSON number is out of range: {value}")
    return number


def parse_example(row):
    """Parse raw JSON fields and preserve the original example ID."""
    return {
        "id": row["id"],
        "query": row["query"],
        "tools": json.loads(
            row["tools"], parse_constant=_reject_json_constant, parse_float=_parse_json_float
        ),
        "answers": json.loads(
            row["answers"], parse_constant=_reject_json_constant, parse_float=_parse_json_float
        ),
    }


def is_valid_tool(tool):
    """Validate the structure of a tool definition."""
    return (
        isinstance(tool, dict)
        and isinstance(tool.get("name"), str)
        and bool(tool["name"].strip())
        and isinstance(tool.get("description"), str)
        and bool(tool["description"].strip())
        and isinstance(tool.get("parameters"), dict)
        and all(
            isinstance(param, dict)
            for param in tool["parameters"].values()
        )
    )


def is_valid_call(call):
    """Validate the structure of a reference function call."""
    return (
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and bool(call["name"].strip())
        and isinstance(call.get("arguments"), dict)
    )


def is_valid(example):
    """Validate tools, reference calls, and argument names."""
    query = example["query"]
    tools = example["tools"]
    answers = example["answers"]

    if not isinstance(query, str) or not query.strip():
        return False

    if not isinstance(tools, list) or not tools:
        return False

    if not isinstance(answers, list) or not answers:
        return False

    if not all(is_valid_tool(tool) for tool in tools):
        return False

    if not all(is_valid_call(call) for call in answers):
        return False

    tool_map = defaultdict(list)

    for tool in tools:
        tool_map[tool["name"]].append(
            set(tool["parameters"])
        )

    for call in answers:
        schemas = tool_map.get(call["name"], [])
        arguments = set(call["arguments"])

        if not any(arguments <= schema for schema in schemas):
            return False

    return True


def deduplicate_tools(tools):
    """Remove identical tool definitions, preserving original order."""
    seen = set()
    unique = []

    for tool in tools:
        key = canonical_json(tool)

        if key not in seen:
            seen.add(key)
            unique.append(tool)

    return unique


def input_key(example):
    """Identify equivalent model inputs."""
    return (
        example["query"].strip(),
        canonical_collection(example["tools"]),
    )


def example_key(example):
    """Identify equivalent inputs and reference answers."""
    return (
        input_key(example),
        canonical_collection(example["answers"]),
    )


def deduplicate_examples(examples):
    """Remove canonical duplicates, keeping the first occurrence."""
    seen = set()
    unique = []

    for example in examples:
        key = example_key(example)

        if key not in seen:
            seen.add(key)
            unique.append(example)

    return unique


def remove_conflicting_inputs(examples):
    """Exclude identical inputs with different reference answers."""
    references = defaultdict(set)

    for example in examples:
        references[input_key(example)].add(
            canonical_collection(example["answers"])
        )

    conflicting = {
        key
        for key, answers in references.items()
        if len(answers) > 1
    }

    return [
        example
        for example in examples
        if input_key(example) not in conflicting
    ]


def build_prompt(query, tools):
    """Construct system and user messages."""
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT + json.dumps(
                tools, ensure_ascii=False
            ),
        },
        {
            "role": "user",
            "content": query,
        },
    ]


def build_completion(answers):
    """Construct the reference assistant message."""
    return [
        {
            "role": "assistant",
            "content": json.dumps(
                answers, ensure_ascii=False
            ),
        }
    ]


def to_chat(example):
    """Convert a parsed example into a conversational SFT example."""
    return {
        "id": example["id"],
        "prompt": build_prompt(
            example["query"],
            example["tools"],
        ),
        "completion": build_completion(
            example["answers"]
        ),
    }


def get_token_lengths(tokenizer, texts):
    """Compute token lengths without truncation or padding."""
    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=False,
        padding=False,
        return_length=True,
        return_attention_mask=False,
    )

    return encoded["length"]


def add_token_lengths(examples, tokenizer, batch_size=256):
    """Compute prompt, completion, and total sequence lengths."""
    for start in tqdm(
        range(0, len(examples), batch_size),
        desc="Tokenizing",
        unit="batch",
    ):
        batch = examples[start:start + batch_size]

        prompts = [
            example["prompt"]
            for example in batch
        ]

        conversations = [
            example["prompt"] + example["completion"]
            for example in batch
        ]

        prompt_texts = tokenizer.apply_chat_template(
            prompts,
            tokenize=False,
            add_generation_prompt=True,
        )

        full_texts = tokenizer.apply_chat_template(
            conversations,
            tokenize=False,
            add_generation_prompt=False,
        )

        prompt_lengths = get_token_lengths(
            tokenizer, prompt_texts
        )

        total_lengths = get_token_lengths(
            tokenizer, full_texts
        )

        for example, p, t in zip(
            batch, prompt_lengths, total_lengths
        ):
            example["prompt_tokens"] = p
            example["completion_tokens"] = t - p
            example["total_tokens"] = t

    return examples


def filter_by_length(examples, max_length=MAX_LENGTH):
    """Exclude overlength sequences without truncation."""
    return [
        example
        for example in examples
        if example["total_tokens"] <= max_length
    ]


def split_examples(
    examples,
    n_train=N_TRAIN,
    n_val=N_VAL,
    n_test=N_TEST,
    seed=SEED,
):
    """Split examples without overlapping query groups."""
    groups = defaultdict(list)

    for example in examples:
        query = example["prompt"][1]["content"].strip()
        groups[query].append(example)

    groups = list(groups.values())

    rng = random.Random(seed)
    rng.shuffle(groups)

    splits = {
        "test": [],
        "validation": [],
        "train": [],
        "reserve": [],
    }

    targets = {
        "test": n_test,
        "validation": n_val,
        "train": n_train,
    }

    for group in groups:
        for name, target in targets.items():
            if len(splits[name]) + len(group) <= target:
                splits[name].extend(group)
                break
        else:
            splits["reserve"].extend(group)

    for name, target in targets.items():
        if len(splits[name]) != target:
            raise ValueError(
                f"Could not fill {name}: "
                f"{len(splits[name])}/{target}"
            )

    return splits


def validate_splits(splits, examples):
    """Verify complete coverage and absence of split leakage."""
    expected_ids = {
        example["id"]
        for example in examples
    }
    if len(expected_ids) != len(examples):
        raise ValueError("Duplicate example IDs in eligible input")

    seen_ids = set()
    query_owners = {}

    for name, split in splits.items():
        for example in split:
            example_id = example["id"]
            query = example["prompt"][1]["content"].strip()

            if example_id in seen_ids:
                raise ValueError(
                    f"Duplicate example ID: {example_id}"
                )

            seen_ids.add(example_id)

            owner = query_owners.setdefault(query, name)

            if owner != name:
                raise ValueError(
                    f"Query overlap between {owner} and {name}"
                )

    if seen_ids != expected_ids:
        raise ValueError("Incomplete or incorrect split coverage")
