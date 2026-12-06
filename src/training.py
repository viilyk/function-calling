"""QLoRA setup and completion-label verification."""

import json
from hashlib import sha256
from itertools import islice
from math import isfinite
from time import perf_counter

from src.config import (
    BATCH_SIZE,
    COMPLETION_ONLY_LOSS,
    DATASET_ID,
    DATASET_REVISION,
    EPOCHS,
    EVAL_STEPS,
    GRAD_ACCUM,
    GRADIENT_CHECKPOINTING,
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGETS,
    LR_SCHEDULER,
    MAX_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    N_TRAIN,
    N_VAL,
    SAVE_STEPS,
    SEED,
    SYSTEM_PROMPT,
    WARMUP_RATIO,
)
from src.modeling import load_model


def training_options(
    *,
    batch_size=BATCH_SIZE,
    eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    max_steps=None,
):
    """Options for the pinned TRL and Transformers releases."""
    return {
        "num_train_epochs": EPOCHS,
        "max_steps": -1 if max_steps is None else max_steps,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "optim": "adamw_torch",
        "learning_rate": LEARNING_RATE,
        "lr_scheduler_type": LR_SCHEDULER,
        # Transformers 5.26 interprets fractional warmup_steps as a ratio.
        "warmup_steps": WARMUP_RATIO,
        "gradient_checkpointing": GRADIENT_CHECKPOINTING,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "seed": SEED,
        "logging_steps": 20,
        "logging_nan_inf_filter": False,
        "eval_strategy": "steps",
        "eval_steps": EVAL_STEPS,
        "save_strategy": "steps",
        "save_steps": SAVE_STEPS,
        "save_total_limit": 3,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "restore_callback_states_from_checkpoint": True,
        "report_to": "none",
        "prediction_loss_only": True,
        "max_length": MAX_LENGTH,
        "packing": False,
        "padding_free": False,
        "completion_only_loss": COMPLETION_ONLY_LOSS,
        "loss_type": "nll",
    }


def load_training_data(prepared_dir, train_limit=None, validation_limit=None):
    """Read the fixed train/validation artifacts and identify the selected records."""
    meta = json.loads((prepared_dir / "meta.json").read_text(encoding="utf-8"))
    for source, expected_id, revision in (
        ("model", MODEL_ID, MODEL_REVISION),
        ("dataset", DATASET_ID, DATASET_REVISION),
    ):
        if (meta[source]["id"], meta[source]["revision"]) != (expected_id, revision):
            raise ValueError(f"Prepared {source} provenance differs from the pinned configuration.")
    if meta["config"]["max_length"] != MAX_LENGTH:
        raise ValueError("Prepared maximum sequence length differs from training configuration.")

    splits, fingerprints = {}, {}
    for split, expected, limit in (
        ("train", N_TRAIN, train_limit),
        ("validation", N_VAL, validation_limit),
    ):
        if meta["splits"][split]["n_examples"] != expected:
            raise ValueError(f"Unexpected split size in metadata for {split}.")
        with (prepared_dir / f"{split}.jsonl").open("rb") as file:
            lines = list(islice(file, limit))
        if len(lines) != min(expected, expected if limit is None else limit) or not lines:
            raise ValueError(f"Unexpected row count for {split}.")
        splits[split] = [json.loads(line) for line in lines]
        fingerprints[split] = {
            "n_examples": len(lines),
            "sha256": sha256(b"".join(lines)).hexdigest(),
        }

    rows = splits["train"] + splits["validation"]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate example IDs in train and validation.")
    for row in rows:
        prompt, completion = row["prompt"], row["completion"]
        if (
            [message["role"] for message in prompt] != ["system", "user"]
            or not prompt[0]["content"].startswith(SYSTEM_PROMPT)
            or [message["role"] for message in completion] != ["assistant"]
        ):
            raise ValueError(f"Unexpected prepared conversation for {row['id']!r}.")
    train_queries = {row["prompt"][1]["content"].strip() for row in splits["train"]}
    if any(row["prompt"][1]["content"].strip() in train_queries for row in splits["validation"]):
        raise ValueError("Query overlap between train and validation.")
    return splits, fingerprints, meta


def expected_sequences(rows, tokenizer):
    """Derive full tokens and expected labels independently of TRL preprocessing."""
    eos_id = tokenizer.eos_token_id
    if eos_id is None or tokenizer.eos_token is None:
        raise ValueError("Training requires the tokenizer's assistant EOS token.")
    sequences = []
    for start in range(0, len(rows), 128):
        batch = rows[start : start + 128]
        prompts = [row["prompt"] for row in batch]
        conversations = [row["prompt"] + row["completion"] for row in batch]
        prefixes = tokenizer.apply_chat_template(
            prompts, tokenize=False, add_generation_prompt=True
        )
        full = tokenizer.apply_chat_template(
            conversations, tokenize=False, add_generation_prompt=False
        )
        prefix_ids = tokenizer(prefixes, add_special_tokens=False, truncation=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False, truncation=False)["input_ids"]
        for row, prefix, text, prefix_tokens, tokens in zip(
            batch,
            prefixes,
            full,
            prefix_ids,
            full_ids,
            strict=True,
        ):
            identifier = row["id"]
            answer = row["completion"][0]["content"]
            boundary = len(prefix_tokens)
            if len(tokens) > MAX_LENGTH:
                raise ValueError(f"Example {identifier!r} exceeds {MAX_LENGTH} tokens.")
            if (
                boundary != row["prompt_tokens"]
                or len(tokens) != row["total_tokens"]
                or len(tokens) - boundary != row["completion_tokens"]
            ):
                raise ValueError(f"Prepared and actual token lengths differ for {identifier!r}.")
            if not boundary or tokens[:boundary] != prefix_tokens:
                raise ValueError(f"Inference prompt token prefix mismatch for {identifier!r}.")
            completion = tokens[boundary:]
            if (
                text != prefix + answer + tokenizer.eos_token + "\n"
                or completion.count(eos_id) != 1
            ):
                raise ValueError(f"Unexpected assistant termination boundary for {identifier!r}.")
            end = completion.index(eos_id)
            if (
                not end
                or tokenizer.decode(
                    completion[:end],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                != answer
            ):
                raise ValueError(f"Target JSON tokens mismatch for {identifier!r}.")
            sequences.append({"input_ids": tokens, "labels": [-100] * boundary + completion})
    return sequences


def verify_prepared_examples(rows, expected, dataset, collate, pad_token_id):
    """Inspect every trainer-prepared row and a mixed-length collated batch."""
    if len(dataset) != len(rows) or len(expected) != len(rows):
        raise ValueError("Trainer changed the number of examples.")
    for row, wanted, actual in zip(rows, expected, dataset, strict=True):
        if any(actual.get(key) != value for key, value in wanted.items()):
            raise ValueError(f"Trainer tokens or completion labels differ for {row['id']!r}.")

    lengths = [len(item["input_ids"]) for item in expected]
    indices = sorted({lengths.index(min(lengths)), lengths.index(max(lengths))})
    collated = collate([dataset[index] for index in indices])
    ids, labels, attention = (
        collated[key].tolist() for key in ("input_ids", "labels", "attention_mask")
    )
    for index, input_ids, label_ids, attention_mask in zip(
        indices,
        ids,
        labels,
        attention,
        strict=True,
    ):
        wanted = expected[index]
        length = lengths[index]
        padding = max(lengths) - length
        if (
            input_ids != wanted["input_ids"] + [pad_token_id] * padding
            or label_ids != wanted["labels"] + [-100] * padding
            or attention_mask != [1] * length + [0] * padding
        ):
            raise ValueError(f"Collated labels or right padding differ for {rows[index]['id']!r}.")
    return {
        "verified_examples": len(expected),
        "collated_examples": len(indices),
        "max_sequence_tokens": max(lengths),
        "supervised_tokens": sum(sum(label != -100 for label in row["labels"]) for row in expected),
    }


def lora_options():
    return {
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": LORA_TARGETS,
    }


def trainable_lora_parameters(model, expected_modules):
    """Check that each intended module has trainable LoRA A/B and all base weights are frozen."""
    adapters = {}
    seen = set()
    for name, parameter in model.named_parameters():
        parts = name.split(".")
        intended = len(parts) >= 4 and parts[-3] in {"lora_A", "lora_B"}
        if intended != parameter.requires_grad:
            raise ValueError(f"Unexpected trainable state for {name}.")
        if intended:
            adapters[name] = parameter
            seen.add((".".join(parts[:-3]), parts[-3]))
    for module in expected_modules:
        if not {(module, "lora_A"), (module, "lora_B")} <= seen:
            raise ValueError(f"Missing LoRA parameters for {module}.")
    if len(adapters) != len(seen) or len(seen) != 2 * len(expected_modules) or not adapters:
        raise ValueError("Unexpected LoRA target coverage.")
    return adapters


def prepare_qlora():
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    base, tokenizer, hardware = load_model()
    if not base.is_loaded_in_4bit:
        raise ValueError("QLoRA requires the 4-bit base model.")
    base.config.use_cache = False
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    # Trainer enables checkpointing with the same kwargs when training begins.
    base = prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    targets = {name for name, _ in base.named_modules() if name.split(".")[-1] in LORA_TARGETS}
    if {name.split(".")[-1] for name in targets} != set(LORA_TARGETS):
        raise ValueError("Configured LoRA targets do not all exist in the base model.")
    model = get_peft_model(base, LoraConfig(**lora_options()), revision=MODEL_REVISION)
    expected_modules = {f"base_model.model.{name}" for name in targets}
    trainable_lora_parameters(model, expected_modules)
    return model, tokenizer, hardware, expected_modules


def training_callback(smoke):
    from transformers import TrainerCallback
    from transformers.trainer_callback import ExportableState

    class TrainingChecks(TrainerCallback, ExportableState):
        def __init__(self, smoke):
            self.smoke = smoke
            self.skipped_steps = 0
            self.skipped_at_start = 0
            self.before = {}
            self.prior_training_seconds = 0.0
            self.started = None

        def state(self):
            elapsed = 0.0 if self.started is None else perf_counter() - self.started
            return {
                "args": {"smoke": self.smoke},
                "attributes": {
                    "skipped_steps": self.skipped_steps,
                    "prior_training_seconds": self.prior_training_seconds + elapsed,
                },
            }

        def on_train_begin(self, args, state, control, model, **kwargs):
            self.started = perf_counter()
            self.skipped_at_start = self.skipped_steps
            if self.smoke:
                self.before = {
                    name: parameter.detach().to("cpu", copy=True)
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                }

        def on_optimizer_step(self, args, state, control, optimizer, **kwargs):
            self.skipped_steps += int(optimizer.step_was_skipped)

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps:
                control.should_log = True

        def on_log(self, args, state, control, logs, **kwargs):
            for key in ("loss", "eval_loss", "train_loss"):
                if key in logs and not isfinite(logs[key]):
                    raise FloatingPointError(
                        f"Non-finite {key} at optimizer step {state.global_step}."
                    )

    return TrainingChecks(smoke)
