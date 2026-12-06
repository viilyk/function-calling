import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import train
from src import training
from src.config import DATASET_ID, DATASET_REVISION, MODEL_ID, MODEL_REVISION, SYSTEM_PROMPT


def test_default_training_settings():
    options = training.training_options()
    assert options["num_train_epochs"] == 3 and options["max_steps"] == -1
    assert options["per_device_train_batch_size"] == 8
    assert options["per_device_eval_batch_size"] == 1
    assert options["gradient_accumulation_steps"] == 2
    assert options["warmup_steps"] == 0.03 and options["lr_scheduler_type"] == "cosine"
    assert options["optim"] == "adamw_torch" and options["learning_rate"] == 2e-4
    assert options["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert options["eval_steps"] == options["save_steps"] == 100
    assert options["metric_for_best_model"] == "eval_loss" and options["load_best_model_at_end"]
    assert options["max_length"] == 1024 and options["completion_only_loss"]
    assert options["loss_type"] == "nll" and not options["packing"]


def _row(identifier, query="ask", answer="[]"):
    return {
        "id": identifier,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT + "[]"},
            {"role": "user", "content": query},
        ],
        "completion": [{"role": "assistant", "content": answer}],
        "prompt_tokens": 2,
        "completion_tokens": len(answer) + 2,
        "total_tokens": len(answer) + 4,
    }


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "N_TRAIN", 2)
    monkeypatch.setattr(training, "N_VAL", 1)
    train.write_json(
        tmp_path / "meta.json",
        {
            "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
            "dataset": {"id": DATASET_ID, "revision": DATASET_REVISION},
            "config": {"max_length": 1024},
            "splits": {"train": {"n_examples": 2}, "validation": {"n_examples": 1}},
        },
    )
    (tmp_path / "train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in [_row("train"), _row("train2", "another")]) + "\n"
    )
    (tmp_path / "validation.jsonl").write_text(json.dumps(_row("val", "other")) + "\n")
    return tmp_path


def test_load_training_data_reads_only_train_and_validation(prepared):
    splits, fingerprints, _ = training.load_training_data(prepared, train_limit=1)
    assert list(splits) == ["train", "validation"]
    assert [row["id"] for row in splits["train"]] == ["train"]
    assert splits["validation"][0]["id"] == "val"
    assert fingerprints["train"]["n_examples"] == 1
    _, full, _ = training.load_training_data(prepared)
    assert full["train"]["sha256"] != fingerprints["train"]["sha256"]


@pytest.mark.parametrize(
    ("row", "error"),
    [
        (_row("train", "distinct"), "Duplicate example IDs"),
        (_row("val", " ask "), "Query overlap"),
    ],
)
def test_load_training_data_rejects_leakage(prepared, row, error):
    (prepared / "validation.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match=error):
        training.load_training_data(prepared)


class Tokenizer:
    eos_token = "~"
    eos_token_id = ord(eos_token)

    def apply_chat_template(self, chats, *, tokenize, add_generation_prompt):
        assert not tokenize
        return ["P:" if add_generation_prompt else f"P:{chat[-1]['content']}~\n" for chat in chats]

    def __call__(self, texts, *, add_special_tokens, truncation):
        assert not add_special_tokens and not truncation
        return {"input_ids": [list(map(ord, text)) for text in texts]}

    def decode(self, tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(map(chr, tokens))


def test_completion_labels_mask_the_prompt_and_include_json_and_eos():
    expected = training.expected_sequences([_row(7)], Tokenizer())
    assert expected == [
        {
            "input_ids": list(map(ord, "P:[]~\n")),
            "labels": [-100, -100, *map(ord, "[]~\n")],
        }
    ]


@pytest.mark.parametrize(
    ("row", "error"),
    [
        (_row(7, answer="[" + " " * 1024 + "]"), "exceeds 1024 tokens"),
        ({**_row(7), "prompt_tokens": 3}, "token lengths differ"),
        (_row(7, answer='["~"]'), "termination boundary"),
    ],
)
def test_completion_validation_rejects_bad_sequences(row, error):
    with pytest.raises(ValueError, match=error):
        training.expected_sequences([row], Tokenizer())


def test_prefix_mismatch_fails_clearly():
    class MergedTokenizer(Tokenizer):
        def __call__(self, texts, **kwargs):
            result = super().__call__(texts, **kwargs)
            for tokens in result["input_ids"]:
                if len(tokens) > 2:
                    tokens[1] = 999
            return result

    with pytest.raises(ValueError, match="prompt token prefix mismatch"):
        training.expected_sequences([_row(7)], MergedTokenizer())


class FakeTensor(list):
    def tolist(self):
        return list(self)


def _collate(items):
    result = {key: FakeTensor() for key in ("input_ids", "labels", "attention_mask")}
    width = max(len(item["input_ids"]) for item in items)
    for item in items:
        length = len(item["input_ids"])
        result["input_ids"].append(item["input_ids"] + [0] * (width - length))
        result["labels"].append(item["labels"] + [-100] * (width - length))
        result["attention_mask"].append([1] * length + [0] * (width - length))
    return result


def test_verify_actual_trainer_rows_and_collated_padding():
    rows = [_row("short"), _row("long", answer="[1]")]
    expected = training.expected_sequences(rows, Tokenizer())
    assert training.verify_prepared_examples(rows, expected, expected, _collate, 0) == {
        "verified_examples": 2,
        "collated_examples": 2,
        "max_sequence_tokens": 7,
        "supervised_tokens": 9,
    }

    def bad_collator(items):
        result = _collate(items)
        result["labels"][0][-1] = 0
        return result

    with pytest.raises(ValueError, match="right padding"):
        training.verify_prepared_examples(rows, expected, expected, bad_collator, 0)
    actual = [{**expected[0], "labels": expected[0]["input_ids"]}, expected[1]]
    with pytest.raises(ValueError, match="completion labels differ"):
        training.verify_prepared_examples(rows, expected, actual, _collate, 0)
    with pytest.raises(ValueError, match="number of examples"):
        training.verify_prepared_examples(rows, expected, expected[:1], _collate, 0)


def test_checks_every_adapter_and_frozen_base():
    name = "base_model.model.layers.0.q_proj"
    weights = [
        (f"{name}.base_layer.weight", SimpleNamespace(requires_grad=False)),
        (f"{name}.lora_A.default.weight", SimpleNamespace(requires_grad=True)),
        (f"{name}.lora_B.default.weight", SimpleNamespace(requires_grad=True)),
    ]
    model = SimpleNamespace(named_parameters=lambda: weights)
    assert len(training.trainable_lora_parameters(model, {name})) == 2
    weights[1][1].requires_grad = False
    with pytest.raises(ValueError, match="Unexpected trainable state"):
        training.trainable_lora_parameters(model, {name})
    weights[1][1].requires_grad = True
    weights[0][1].requires_grad = True
    with pytest.raises(ValueError, match="Unexpected trainable state"):
        training.trainable_lora_parameters(model, {name})
    weights[0][1].requires_grad = False
    weights.pop()
    with pytest.raises(ValueError, match="Missing LoRA parameters"):
        training.trainable_lora_parameters(model, {name})


def test_cli_validates_arguments_and_protects_existing_run(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        train.parse_args(["--output-dir", str(tmp_path), "--batch-size", "0"])
    run = Mock()
    monkeypatch.setattr(train, "_train", run)
    target = tmp_path / "train-run"
    argv = [
        "--output-dir",
        str(target),
        "--batch-size",
        "2",
        "--eval-batch-size",
        "3",
        "--gradient-accumulation-steps",
        "8",
        "--train-limit",
        "32",
        "--validation-limit",
        "8",
        "--max-steps",
        "12",
    ]
    train.main(argv)
    args, output = run.call_args.args
    assert output == target.resolve()
    assert (args.batch_size, args.eval_batch_size, args.gradient_accumulation_steps) == (2, 3, 8)
    assert (args.train_limit, args.validation_limit, args.max_steps) == (32, 8, 12)
    with pytest.raises(FileExistsError):
        train.main(argv)
    with pytest.raises(ValueError, match="existing training experiment"):
        train.main(argv + ["--resume-from-checkpoint", str(target / "checkpoint-100")])
    run.assert_called_once()


def test_explicit_resume_validates_manifest_and_checkpoint(tmp_path):
    compatibility = {"training": {"fp16": True}, "splits": {"train": "same"}}
    train.write_json(tmp_path / "experiment.json", {"compatibility": compatibility})
    checkpoint = tmp_path / "checkpoints" / "checkpoint-100"
    checkpoint.mkdir(parents=True)
    for filename in (
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "adapter_config.json",
        "adapter_model.safetensors",
        "scaler.pt",
    ):
        (checkpoint / filename).touch()
    train.write_json(
        checkpoint / "trainer_state.json",
        {
            "global_step": 100,
            "max_steps": 200,
            "best_model_checkpoint": str(checkpoint.resolve()),
        },
    )
    assert train.validate_resume(tmp_path, checkpoint, compatibility) == (checkpoint.resolve(), 100)
    with pytest.raises(ValueError, match="configuration"):
        train.validate_resume(
            tmp_path, checkpoint, {**compatibility, "splits": {"train": "changed"}}
        )
    with pytest.raises(ValueError, match="latest checkpoint"):
        train.validate_resume(tmp_path, tmp_path / "checkpoint-100", compatibility)
    (checkpoint / "scaler.pt").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        train.validate_resume(tmp_path, checkpoint, compatibility)


def test_training_reuses_loader_and_attaches_one_lora(monkeypatch):
    import sys

    from src.config import LORA_TARGETS

    module_names = [f"model.layers.0.{name}" for name in LORA_TARGETS]
    base = SimpleNamespace(
        is_loaded_in_4bit=True,
        config=SimpleNamespace(use_cache=True),
        named_modules=lambda: [(name, None) for name in module_names],
    )
    tokenizer = SimpleNamespace(padding_side="left")
    load = Mock(return_value=(base, tokenizer, {"compute_dtype": "torch.float16"}))
    wrapped = SimpleNamespace(
        named_parameters=lambda: [
            (
                f"base_model.model.{name}.lora_{side}.default.weight",
                SimpleNamespace(requires_grad=True),
            )
            for name in module_names
            for side in ("A", "B")
        ]
    )
    peft = SimpleNamespace(
        LoraConfig=Mock(),
        prepare_model_for_kbit_training=Mock(return_value=base),
        get_peft_model=Mock(return_value=wrapped),
    )
    monkeypatch.setattr(training, "load_model", load)
    monkeypatch.setitem(sys.modules, "peft", peft)

    model, _, _, targets = training.prepare_qlora()

    assert model is wrapped and len(targets) == len(LORA_TARGETS)
    assert tokenizer.padding_side == "right" and not base.config.use_cache
    load.assert_called_once_with()
    peft.prepare_model_for_kbit_training.assert_called_once_with(
        base,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    peft.LoraConfig.assert_called_once_with(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )
    peft.get_peft_model.assert_called_once_with(
        base,
        peft.LoraConfig.return_value,
        revision=MODEL_REVISION,
    )


def test_callback_records_skipped_updates_and_checks_finite_losses(monkeypatch):
    import sys

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(TrainerCallback=type("CB", (), {}))
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.trainer_callback",
        SimpleNamespace(ExportableState=type("Exportable", (), {})),
    )
    checks = training.training_callback(smoke=False)
    state = SimpleNamespace(global_step=12, max_steps=12)
    control = SimpleNamespace(should_log=False)
    checks.on_optimizer_step(None, state, control, SimpleNamespace(step_was_skipped=True))
    checks.on_optimizer_step(None, state, control, SimpleNamespace(step_was_skipped=False))
    assert checks.state()["attributes"]["skipped_steps"] == 1
    checks.on_step_end(None, state, control)
    assert control.should_log
    with pytest.raises(FloatingPointError, match="Non-finite eval_loss"):
        checks.on_log(None, state, control, {"eval_loss": float("nan")})
