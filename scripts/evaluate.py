"""Evaluate the pinned baseline or a local LoRA adapter on a prepared split."""

import argparse
import json
import platform
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from pathlib import Path

from src.config import (
    DATASET_ID,
    DATASET_REVISION,
    DOUBLE_QUANT,
    LOAD_IN_4BIT,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    PREPARED_DATA_DIR,
    QUANT_TYPE,
    SYSTEM_PROMPT,
)
from src.inference import generate_predictions
from src.metrics import aggregate_metrics, score_example, score_reference_compatible
from src.modeling import load_model


def read_jsonl(path, limit=None):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in islice(file, limit)]


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def _tools_and_reference(row):
    system_message = row["prompt"][0]["content"]
    if not system_message.startswith(SYSTEM_PROMPT):
        raise ValueError(f"Unexpected system prompt for example {row['id']!r}")
    tools = json.loads(system_message[len(SYSTEM_PROMPT) :])
    reference = json.loads(row["completion"][0]["content"])
    return tools, reference


def training_tool_names(train_rows):
    """Collect name-level exposure separately from prompts and target calls."""
    prompt_names, called_names = set(), set()
    for row in train_rows:
        tools, reference = _tools_and_reference(row)
        prompt_names.update(tool["name"] for tool in tools)
        called_names.update(call["name"] for call in reference)
    return prompt_names, called_names


def _subset_labels(tools, reference, completion_tokens, train_prompt_names, train_call_names):
    called = {call["name"] for call in reference}
    available = {tool["name"] for tool in tools}
    if not reference:
        scenario = "no_calls"
    elif len(reference) == 1:
        scenario = "single_call"
    elif len(called) == 1:
        scenario = "repeated_single_tool"
    elif len(called) == len(reference):
        scenario = "multiple_distinct_tools"
    else:
        scenario = "multiple_tools_with_repeated_calls"

    # Allocate completion lengths into fixed bins without inspecting split outcomes.
    length_bin = f"{MAX_NEW_TOKENS + 1}+"
    for lower, upper in [(0, 32), (33, 64), (65, 128), (129, MAX_NEW_TOKENS)]:
        if completion_tokens <= upper:
            length_bin = f"{lower}-{upper}"
            break

    return {
        "calling_scenario": scenario,
        "distractor_tool_names": "present" if available - called else "absent",
        "reference_tools_unseen_in_training_prompts": "any"
        if called - train_prompt_names
        else "none",
        "reference_tools_unseen_in_training_calls": "any" if called - train_call_names else "none",
        "available_tool_definitions": str(len(tools)),
        "reference_completion_tokens": length_bin,
    }


def _summarize(rows):
    return {
        "strict": aggregate_metrics(row["strict"] for row in rows),
        "reference_compatible": aggregate_metrics(row["reference_compatible"] for row in rows),
    }


def score_predictions(predictions, examples, *, train_prompt_names, train_call_names):
    """Rescore saved predictions against the same prepared examples, with no GPU."""
    if len(predictions) != len(examples):
        raise ValueError("Prediction and reference counts differ.")
    ids = set()
    rows = []
    subsets = defaultdict(lambda: defaultdict(list))
    for example, prediction in zip(examples, predictions, strict=True):
        example_id = example["id"]
        if prediction["id"] != example_id or type(prediction["id"]) is not type(example_id):
            raise ValueError(f"Prediction/reference ID mismatch for example {example_id!r}.")
        if example_id in ids:
            raise ValueError(f"Duplicate evaluation ID {example_id!r}.")
        ids.add(example_id)

        tools, reference = _tools_and_reference(example)
        text = prediction["prediction"]
        labels = _subset_labels(
            tools,
            reference,
            example["completion_tokens"],
            train_prompt_names,
            train_call_names,
        )
        scored = {
            "id": example_id,
            "strict": score_example(text, reference, tools=tools),
            "reference_compatible": score_reference_compatible(text, reference),
            "subsets": labels,
        }
        rows.append(scored)
        for dimension, label in labels.items():
            subsets[dimension][label].append(scored)

    return rows, {
        **_summarize(rows),
        "subsets": {
            dimension: {label: _summarize(group) for label, group in sorted(groups.items())}
            for dimension, groups in subsets.items()
        },
    }


def _dependency_versions():
    versions = {"python": platform.python_version()}
    for package in (
        "torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "peft",
        "tokenizers",
        "huggingface-hub",
        "jinja2",
        "safetensors",
        "tqdm",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--adapter", type=Path, help="Local PEFT adapter directory")
    parser.add_argument("--batch-size", type=_positive_int, default=1)
    parser.add_argument("--limit", type=_positive_int, help="Evaluate only the first N examples")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this run")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")

    meta = json.loads((PREPARED_DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    for source, expected_id, expected_revision in (
        ("dataset", DATASET_ID, DATASET_REVISION),
        ("model", MODEL_ID, MODEL_REVISION),
    ):
        if (meta[source]["id"], meta[source]["revision"]) != (expected_id, expected_revision):
            raise ValueError(f"Prepared data {source} provenance differs from the pinned config.")

    examples = read_jsonl(PREPARED_DATA_DIR / f"{args.split}.jsonl", args.limit)
    expected = meta["splits"][args.split]["n_examples"]
    if not examples or len(examples) != min(args.limit or expected, expected):
        raise ValueError(f"Unexpected row count for {args.split} split.")
    train_rows = read_jsonl(PREPARED_DATA_DIR / "train.jsonl")
    if len(train_rows) != meta["splits"]["train"]["n_examples"]:
        raise ValueError("Unexpected row count for train split.")
    train_prompt_names, train_call_names = training_tool_names(train_rows)
    del train_rows

    args.output_dir.mkdir(parents=True, exist_ok=False)
    model, tokenizer, hardware = load_model(args.adapter)
    write_json(
        args.output_dir / "experiment.json",
        {
            "mode": "lora" if args.adapter else "baseline",
            "adapter_path": str(args.adapter.resolve()) if args.adapter else None,
            "split": args.split,
            "limit": args.limit,
            "n_examples": len(examples),
            "prepared_data_dir": str(PREPARED_DATA_DIR.resolve()),
            "prepared_data_config": meta["config"],
            "dataset": meta["dataset"],
            "model": meta["model"],
            "tokenizer_revision": MODEL_REVISION,
            "quantization": {
                "load_in_4bit": LOAD_IN_4BIT,
                "quant_type": QUANT_TYPE,
                "double_quant": DOUBLE_QUANT,
            },
            "generation": {
                "batch_size": args.batch_size,
                "strategy": "greedy",
                "max_new_tokens": MAX_NEW_TOKENS,
                "use_cache": True,
                "padding_side": tokenizer.padding_side,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": model.generation_config.eos_token_id,
                "model_context_tokens": model.config.max_position_embeddings,
            },
            "dependencies": _dependency_versions(),
            "gpu": hardware,
        },
    )
    predictions, performance = generate_predictions(
        model,
        tokenizer,
        examples,
        batch_size=args.batch_size,
    )
    write_jsonl(args.output_dir / "predictions.jsonl", predictions)
    write_json(args.output_dir / "performance.json", performance)

    scored, summary = score_predictions(
        predictions,
        examples,
        train_prompt_names=train_prompt_names,
        train_call_names=train_call_names,
    )
    write_jsonl(args.output_dir / "per_example_metrics.jsonl", scored)
    write_json(args.output_dir / "metrics.json", summary)
    print(f"Evaluated {len(scored)} {args.split} examples. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
