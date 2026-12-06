import csv
import json
import platform
from collections import Counter
from importlib.metadata import version

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from src.config import (
    DATASET_FILENAME,
    DATASET_ID,
    DATASET_REVISION,
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    N_TEST,
    N_TRAIN,
    N_VAL,
    PREPARED_DATA_DIR,
    SEED,
)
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


def save_jsonl(examples, path):
    with path.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(
                json.dumps(example, ensure_ascii=False) + "\n"
            )


def save_json(obj, path):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def clean_dataset(raw):
    stats = {
        "raw_examples": len(raw),
    }

    examples = []
    rejected = Counter()
    removed_tools = 0

    for row in raw:
        try:
            example = parse_example(row)
        except (ValueError, TypeError):
            rejected["invalid_json"] += 1
            continue

        if not is_valid(example):
            rejected["invalid_structure_or_reference"] += 1
            continue

        original_count = len(example["tools"])

        example["tools"] = deduplicate_tools(
            example["tools"]
        )

        removed_tools += (
            original_count - len(example["tools"])
        )

        examples.append(example)

    stats["rejected_examples"] = dict(rejected)
    stats["valid_examples"] = len(examples)
    stats["removed_tool_definitions"] = removed_tools

    unique = deduplicate_examples(examples)

    stats["removed_duplicate_examples"] = (
        len(examples) - len(unique)
    )

    cleaned = remove_conflicting_inputs(unique)

    stats["removed_conflicting_examples"] = (
        len(unique) - len(cleaned)
    )

    stats["cleaned_examples"] = len(cleaned)

    return cleaned, stats


def save_splits(splits, output_dir):
    output_dir.mkdir(parents=True)

    for name, examples in splits.items():
        save_jsonl(
            examples,
            output_dir / f"{name}.jsonl",
        )

    with (output_dir / "splits.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f)

        writer.writerow(["id", "split"])

        for name, examples in splits.items():
            for example in examples:
                writer.writerow([
                    example["id"],
                    name,
                ])


def summarize_split(examples):
    if not examples:
        return {"n_examples": 0}

    n = len(examples)

    return {
        "n_examples": n,

        "unique_queries": len({
            example["prompt"][1]["content"].strip()
            for example in examples
        }),

        "mean_prompt_tokens": sum(
            example["prompt_tokens"]
            for example in examples
        ) / n,

        "mean_completion_tokens": sum(
            example["completion_tokens"]
            for example in examples
        ) / n,

        "mean_total_tokens": sum(
            example["total_tokens"]
            for example in examples
        ) / n,

        "max_total_tokens": max(
            example["total_tokens"]
            for example in examples
        ),

        "completions_exceeding_generation_limit": sum(
            example["completion_tokens"] > MAX_NEW_TOKENS
            for example in examples
        ),
    }


def main():
    if PREPARED_DATA_DIR.exists():
        raise FileExistsError(
            f"{PREPARED_DATA_DIR} already exists. Set DATA_DIR to a fresh location."
        )

    print("Dataset revision:", DATASET_REVISION)
    print("Model revision:", MODEL_REVISION)

    print("\nLoading dataset...")

    # Resolve the source file by commit before loading it. The datasets Hub
    # loader can fall back to a cached copy without checking its revision.
    dataset_path = hf_hub_download(
        repo_id=DATASET_ID,
        filename=DATASET_FILENAME,
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    raw = load_dataset("json", data_files=dataset_path, split="train")

    print("Raw examples:", len(raw))

    print("\nCleaning dataset...")

    examples, stats = clean_dataset(raw)

    print(json.dumps(stats, indent=2))

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )

    print("\nFormatting examples...")

    formatted = [
        to_chat(example)
        for example in examples
    ]

    del examples, raw

    print("\nComputing token lengths...")

    add_token_lengths(formatted, tokenizer)

    eligible = filter_by_length(
        formatted,
        max_length=MAX_LENGTH,
    )

    stats["removed_overlength_examples"] = (
        len(formatted) - len(eligible)
    )

    stats["eligible_examples"] = len(eligible)

    print("Eligible examples:", len(eligible))
    print(
        "Removed overlength:",
        stats["removed_overlength_examples"],
    )

    del formatted

    print("\nCreating dataset splits...")

    splits = split_examples(eligible)

    validate_splits(splits, eligible)

    split_stats = {
        name: summarize_split(examples)
        for name, examples in splits.items()
    }

    print(json.dumps(split_stats, indent=2))

    print("\nSaving prepared datasets...")

    save_splits(splits, PREPARED_DATA_DIR)

    metadata = {
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "split": "train",
        },

        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
        },

        "config": {
            "seed": SEED,
            "max_length": MAX_LENGTH,
            "max_new_tokens": MAX_NEW_TOKENS,
            "n_train": N_TRAIN,
            "n_val": N_VAL,
            "n_test": N_TEST,
            "group_by": "stripped_query",
        },

        "preparation": stats,

        "splits": split_stats,

        "environment": {
            "python": platform.python_version(),
            "datasets": version("datasets"),
            "transformers": version("transformers"),
            "tokenizers": version("tokenizers"),
            "huggingface_hub": version("huggingface-hub"),
            "jinja2": version("jinja2"),
        },
    }

    save_json(
        metadata,
        PREPARED_DATA_DIR / "meta.json",
    )

    print("\nData preparation completed.")
    print("Output directory:", PREPARED_DATA_DIR)


if __name__ == "__main__":
    main()
