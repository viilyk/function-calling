"""Audit teacher-forced loss on the first 16 validation examples without training."""

import argparse
import json
from importlib.metadata import version
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from scripts.evaluate import read_jsonl
from src.config import MODEL_ID, MODEL_REVISION, PREPARED_DATA_DIR
from src.modeling import require_cuda
from src.training import (
    expected_sequences,
    prepare_qlora,
    training_options,
    verify_prepared_examples,
)

N_EXAMPLES = 16
ABS_TOL = 0.002
REL_TOL = 0.005


def explicit_loss(torch, model, batch):
    """Project only the positions that predict a supervised next token."""
    labels = batch["labels"][0, 1:]
    positions = labels.ne(-100).nonzero(as_tuple=True)[0]
    targets = labels[positions]
    if not targets.numel():
        raise ValueError("No supervised next-token labels.")
    logits = (
        model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            logits_to_keep=positions,
            use_cache=False,
        )
        .logits[0]
        .float()
    )
    nll = torch.nn.functional.cross_entropy(logits, targets, reduction="sum", ignore_index=-100)
    return nll.item(), targets.numel(), logits.argmax(dim=-1).eq(targets).sum().item()


def close_loss(explicit, actual):
    return isclose(explicit, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def evaluate_loss(torch, trainer, rows):
    trainer.audited.clear()
    metrics = trainer.evaluate()
    scored = trainer.audited
    if len(scored) != len(rows):
        raise RuntimeError("Trainer did not score every validation example.")
    count = sum(row["supervised_tokens"] for row in scored)
    summed_nll = sum(row["summed_nll"] for row in scored)
    example_mean = mean(row["token_mean_loss"] for row in scored)
    trainer_mean = mean(row["trl_loss"] for row in scored)

    # Exercise the training denominator across two separate microbatches in eval mode.
    batches = [
        trainer._prepare_inputs(trainer.data_collator([trainer.eval_dataset[index]]))
        for index in range(2)
    ]
    denominator = trainer._get_num_items_in_batch(batches, trainer.args.device)
    expected_count = sum(row["supervised_tokens"] for row in scored[:2])
    if denominator is None or int(denominator) != expected_count:
        raise RuntimeError(f"Trainer accumulation denominator {denominator} != {expected_count}.")
    with torch.no_grad(), trainer.compute_loss_context_manager():
        accumulated = sum(
            trainer.compute_loss(
                trainer.model_wrapped,
                dict(batch),
                num_items_in_batch=denominator,
            ).item()
            for batch in batches
        )
    trainer._metrics["eval"].clear()  # The extra probe is outside the evaluation loop.
    expected_accumulated = sum(row["summed_nll"] for row in scored[:2]) / expected_count
    if not isfinite(accumulated):
        raise FloatingPointError("TRL returned non-finite loss for the accumulation probe.")

    return {
        "n_examples": len(scored),
        "summed_nll": summed_nll,
        "supervised_tokens": count,
        "token_mean_loss": summed_nll / count,
        "example_mean_loss": example_mean,
        "trl_eval_loss": metrics["eval_loss"],
        "completion_token_accuracy": sum(row["correct_tokens"] for row in scored) / count,
        "max_per_example_loss_delta": max(
            abs(row["token_mean_loss"] - row["trl_loss"]) for row in scored
        ),
        "accumulation_probe": {
            "example_ids": [row["id"] for row in scored[:2]],
            "supervised_tokens": expected_count,
            "explicit_loss": expected_accumulated,
            "trl_accumulated_loss": accumulated,
        },
        "agreement": (
            all(close_loss(row["token_mean_loss"], row["trl_loss"]) for row in scored)
            and close_loss(expected_accumulated, accumulated)
            and isclose(trainer_mean, metrics["eval_loss"], abs_tol=1e-6, rel_tol=1e-6)
        ),
        "examples": list(scored),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter", type=Path, help="Compare this local LoRA adapter with the base"
    )
    args = parser.parse_args(argv)
    versions = {name: version(name) for name in ("trl", "transformers", "torch")}
    if (versions["trl"], versions["transformers"]) != ("1.15.0", "5.26.0"):
        raise RuntimeError(
            f"Use TRL 1.15.0 and Transformers 5.26.0 for this audit. Found {versions}."
        )
    torch = require_cuda()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device for the loss audit.")
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if args.adapter is not None:
        args.adapter = args.adapter.resolve()
        config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
        if config["peft_type"] != "LORA" or config["base_model_name_or_path"] != MODEL_ID:
            raise ValueError("Expected a local LoRA adapter for the pinned Qwen model.")
        if config.get("revision") not in (None, MODEL_REVISION):
            raise ValueError("Adapter base revision differs from the pinned revision.")

    rows = read_jsonl(PREPARED_DATA_DIR / "validation.jsonl", N_EXAMPLES)
    if len(rows) != N_EXAMPLES:
        raise ValueError(f"Expected {N_EXAMPLES} validation examples.")
    model, tokenizer, gpu, _ = prepare_qlora()
    expected = expected_sequences(rows, tokenizer)
    data = Dataset.from_list(
        [{"prompt": row["prompt"], "completion": row["completion"]} for row in rows]
    )
    bf16 = gpu["compute_dtype"] == "torch.bfloat16"
    options = training_options(batch_size=1, eval_batch_size=1)
    options.update(fp16=not bf16, bf16=bf16, disable_tqdm=True)

    class LossAuditTrainer(SFTTrainer):
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            index = len(self.audited)
            wanted = expected[index]
            with torch.no_grad(), self.compute_loss_context_manager():
                batch = self._prepare_inputs(inputs)
                if (
                    batch["input_ids"].tolist() != [wanted["input_ids"]]
                    or batch["labels"].tolist() != [wanted["labels"]]
                    or batch["attention_mask"].tolist() != [[1] * len(wanted["input_ids"])]
                ):
                    raise ValueError(
                        f"Unexpected evaluation batch for example {rows[index]['id']!r}."
                    )
                nll, count, correct = explicit_loss(torch, model, batch)

            result = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
            trl_loss = result[0].item()
            if not isfinite(nll) or not isfinite(trl_loss):
                raise FloatingPointError(f"Non-finite loss for example {rows[index]['id']!r}.")
            self.audited.append(
                {
                    "id": rows[index]["id"],
                    "summed_nll": nll,
                    "supervised_tokens": count,
                    "correct_tokens": correct,
                    "token_mean_loss": nll / count,
                    "trl_loss": trl_loss,
                }
            )
            return result

    # TRL inspects train_dataset at construction. Only evaluate() is called.
    with TemporaryDirectory() as output_dir:
        trainer = LossAuditTrainer(
            model=model,
            args=SFTConfig(output_dir=output_dir, **options),
            processing_class=tokenizer,
            train_dataset=data,
            eval_dataset=data,
        )
        trainer.audited = []
        verification = verify_prepared_examples(
            rows,
            expected,
            trainer.eval_dataset,
            trainer.data_collator,
            tokenizer.pad_token_id,
        )
        model.eval()
        with model.disable_adapter():
            reports = {"base": evaluate_loss(torch, trainer, rows)}
        if args.adapter is not None:
            loaded = model.load_adapter(str(args.adapter), "audit", is_trainable=False)
            if loaded.missing_keys or loaded.unexpected_keys:
                raise ValueError(f"Adapter weights did not load cleanly: {loaded}")
            model.set_adapter("audit", inference_mode=True)
            model.eval()
            reports["adapter"] = evaluate_loss(torch, trainer, rows)

    print(
        json.dumps(
            {
                "versions": versions,
                "model_revision": MODEL_REVISION,
                "gpu": gpu,
                "adapter_path": str(args.adapter) if args.adapter is not None else None,
                "label_verification": verification,
                "tolerance": {"absolute": ABS_TOL, "relative": REL_TOL},
                "results": reports,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if all(report["agreement"] for report in reports.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
