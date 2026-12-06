"""Train a QLoRA adapter on the prepared train and validation splits."""

import argparse
import fcntl
import json
import os
import platform
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.config import (
    BATCH_SIZE,
    DOUBLE_QUANT,
    GRAD_ACCUM,
    LOAD_IN_4BIT,
    MODEL_REVISION,
    PREPARED_DATA_DIR,
    QUANT_TYPE,
)
from src.modeling import require_cuda
from src.training import (
    expected_sequences,
    load_training_data,
    lora_options,
    prepare_qlora,
    trainable_lora_parameters,
    training_callback,
    training_options,
    verify_prepared_examples,
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=positive_int, default=BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=positive_int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=positive_int, default=GRAD_ACCUM)
    parser.add_argument("--train-limit", type=positive_int)
    parser.add_argument("--validation-limit", type=positive_int)
    parser.add_argument(
        "--max-steps", type=positive_int, help="Short smoke run with adapter checks"
    )
    parser.add_argument("--resume-from-checkpoint", type=Path, help="Latest checkpoint of this run")
    return parser.parse_args(argv)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def validate_resume(output_dir, checkpoint, compatibility):
    """Only resume a complete checkpoint in its original, unfinished run."""
    manifest = json.loads((output_dir / "experiment.json").read_text(encoding="utf-8"))
    if manifest["compatibility"] != compatibility:
        raise ValueError("Resume configuration, data, precision, or dependency versions differ.")
    if (output_dir / "summary.json").exists() or (output_dir / "adapter").exists():
        raise ValueError("This run has already exported an adapter or training summary.")

    checkpoint = checkpoint.resolve()
    checkpoint_root = output_dir.resolve() / "checkpoints"
    steps = [
        int(path.name.removeprefix("checkpoint-"))
        for path in checkpoint_root.glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit()
    ]
    if not steps or checkpoint != checkpoint_root / f"checkpoint-{max(steps)}":
        raise ValueError(
            "Resume requires the latest checkpoint in this experiment's output directory."
        )

    expected_files = {
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "adapter_config.json",
        "adapter_model.safetensors",
    }
    if compatibility["training"]["fp16"]:
        expected_files.add("scaler.pt")
    if any(not (checkpoint / name).is_file() for name in expected_files):
        raise ValueError(f"Incomplete training checkpoint at {checkpoint}.")
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    if state["global_step"] != max(steps) or state["global_step"] >= state["max_steps"]:
        raise ValueError("Checkpoint is inconsistent or already at the configured final step.")
    best_path = Path(state["best_model_checkpoint"] or "").resolve()
    if (
        best_path.parent != checkpoint_root
        or not (best_path / "adapter_model.safetensors").is_file()
    ):
        raise ValueError("The checkpoint's best adapter is missing from this run.")
    return checkpoint, state["global_step"]


def _loss_history(logs):
    fields = {"step", "epoch", "loss", "eval_loss", "train_loss", "learning_rate", "grad_norm"}
    return [
        {key: value if isfinite(value) else None for key, value in row.items() if key in fields}
        for row in logs
        if any(key in row for key in ("loss", "eval_loss", "train_loss"))
    ]


def _train(args, output_dir):
    torch = require_cuda()
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Run training in one process with exactly one visible CUDA device.")
    from datasets import Dataset
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    splits, fingerprints, meta = load_training_data(
        PREPARED_DATA_DIR,
        args.train_limit,
        args.validation_limit,
    )
    dependencies = {
        "python": platform.python_version(),
        **{
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "trl",
                "datasets",
                "accelerate",
                "peft",
                "bitsandbytes",
                "tokenizers",
                "huggingface-hub",
                "jinja2",
                "safetensors",
            )
        },
    }
    options = training_options(
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
    )
    set_seed(options["seed"])
    model, tokenizer, gpu, expected_modules = prepare_qlora()
    bf16 = gpu["compute_dtype"] == "torch.bfloat16"
    options.update(bf16=bf16, fp16=not bf16)
    compatibility = {
        "training": options,
        "lora": lora_options(),
        "quantization": {
            "load_in_4bit": LOAD_IN_4BIT,
            "quant_type": QUANT_TYPE,
            "double_quant": DOUBLE_QUANT,
        },
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "model": meta["model"],
        "tokenizer_revision": MODEL_REVISION,
        "dataset": meta["dataset"],
        "splits": fingerprints,
        "dependencies": dependencies,
    }
    resume, start_step = None, 0
    if args.resume_from_checkpoint is not None:
        resume, start_step = validate_resume(output_dir, args.resume_from_checkpoint, compatibility)

    expected = {name: expected_sequences(rows, tokenizer) for name, rows in splits.items()}
    datasets = {
        name: Dataset.from_list(
            [{"prompt": row["prompt"], "completion": row["completion"]} for row in rows]
        )
        for name, rows in splits.items()
    }
    callback = training_callback(smoke=args.max_steps is not None)
    # TRL 1.15 casts quantized adapters to BF16 at construction. Preserve the
    # original FP32 values on the FP16 path for the optimizer and GradScaler.
    original_adapters = (
        {}
        if bf16
        else {
            name: parameter.detach().clone()
            for name, parameter in trainable_lora_parameters(model, expected_modules).items()
        }
    )
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(output_dir=str(output_dir / "checkpoints"), **options),
        processing_class=tokenizer,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        callbacks=[callback],
    )
    adapters = trainable_lora_parameters(trainer.model, expected_modules)
    if original_adapters:
        for name, parameter in adapters.items():
            parameter.data = original_adapters[name]
        del original_adapters
    if not trainer.model_accepts_loss_kwargs:
        raise RuntimeError("Trainer did not enable token-aware loss normalization.")

    checks = {
        name: verify_prepared_examples(
            splits[name],
            expected[name],
            prepared,
            trainer.data_collator,
            tokenizer.pad_token_id,
        )
        for name, prepared in (
            ("train", trainer.train_dataset),
            ("validation", trainer.eval_dataset),
        )
    }
    trainable, total = model.get_nb_trainable_parameters()
    if resume is None:
        write_json(
            output_dir / "experiment.json",
            {
                "compatibility": compatibility,
                "gpu": gpu,
                "trainable_parameters": trainable,
                "total_parameters": total,
                "label_verification": checks,
            },
        )

    torch.cuda.synchronize(model.device)
    torch.cuda.reset_peak_memory_stats(model.device)
    started = perf_counter()
    trainer.train(resume_from_checkpoint=None if resume is None else str(resume))
    torch.cuda.synchronize(model.device)
    elapsed = perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated(model.device)
    peak_reserved = torch.cuda.max_memory_reserved(model.device)
    state = trainer.state
    history = _loss_history(state.log_history)
    if not any(row["step"] == state.global_step and "eval_loss" in row for row in history):
        raise RuntimeError("The final optimizer step has no validation loss.")
    if (
        state.best_model_checkpoint is None
        or state.best_metric is None
        or not isfinite(state.best_metric)
    ):
        raise RuntimeError("Training finished without a finite best validation checkpoint.")

    checks_callback = next(
        cb for cb in trainer.callback_handler.callbacks if type(cb) is type(callback)
    )
    applied_steps = state.global_step - checks_callback.skipped_steps
    if args.max_steps is not None:
        if applied_steps - (start_step - checks_callback.skipped_at_start) < 2:
            raise RuntimeError("Smoke test requires at least two successful optimizer updates.")
        changed = False
        for name, parameter in trainer.model.named_parameters():
            if name in checks_callback.before:
                current = parameter.detach().cpu()
                if not torch.isfinite(current).all():
                    raise FloatingPointError(f"Non-finite adapter parameter {name}.")
                changed |= not torch.equal(current, checks_callback.before[name])
        if not changed:
            raise RuntimeError("The best adapter did not change during the smoke test.")

    destination = output_dir / "adapter"
    with TemporaryDirectory(dir=output_dir) as temporary:
        staged = Path(temporary) / "adapter"
        trainer.model.save_pretrained(staged, safe_serialization=True)
        tokenizer.save_pretrained(staged)
        staged.rename(destination)

    write_json(
        output_dir / "summary.json",
        {
            "global_step": state.global_step,
            "resumed_from_step": start_step,
            "optimizer_updates": applied_steps,
            "skipped_optimizer_steps": checks_callback.skipped_steps,
            "session_training_seconds": elapsed,
            "training_seconds_including_prior_checkpoint": (
                checks_callback.prior_training_seconds + elapsed
            ),
            "warmup_optimizer_steps": trainer.args.get_warmup_steps(state.max_steps),
            "peak_cuda_allocated_bytes": peak_allocated,
            "peak_cuda_reserved_bytes": peak_reserved,
            "best_checkpoint": state.best_model_checkpoint,
            "best_validation_loss": state.best_metric,
            "adapter_path": str(destination),
            "log_history": history,
        },
    )
    print(f"Saved best adapter to {destination}")


def main(argv=None):
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    if output_dir.is_relative_to(PREPARED_DATA_DIR.resolve()):
        raise ValueError("Choose an output directory outside the prepared dataset.")
    if args.resume_from_checkpoint is None:
        output_dir.mkdir(parents=True, exist_ok=False)
    elif not (output_dir / "experiment.json").is_file():
        raise ValueError("Resume requires an existing training experiment.")

    with (output_dir / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(args, output_dir)


if __name__ == "__main__":
    main()
