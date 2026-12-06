import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import evaluate
from src import inference, modeling
from src.config import DATASET_ID, DATASET_REVISION, MAX_NEW_TOKENS, MODEL_ID, MODEL_REVISION
from src.data import to_chat


class BatchEncoding(dict):
    def to(self, device):
        assert device == "cuda:0"
        return self


class Generated:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        rows, tokens = key
        return Generated([row[tokens] for row in self.rows[rows]])

    def tolist(self):
        return self.rows


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        assert [message["role"] for message in messages] == ["system", "user"]
        return messages[1]["content"]

    def __call__(self, prompts, **kwargs):
        assert self.padding_side == "left"
        assert kwargs == {
            "return_tensors": "pt",
            "padding": True,
            "truncation": False,
            "add_special_tokens": False,
            "return_attention_mask": True,
        }
        width = max(map(len, prompts))
        return BatchEncoding(
            input_ids=SimpleNamespace(shape=(len(prompts), width)),
            attention_mask=[[0] * (width - len(text)) + [1] * len(text) for text in prompts],
        )

    def decode(self, tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(chr(token) for token in tokens if token not in {0, 3, 4})


@pytest.fixture
def cuda_mock(monkeypatch):
    cuda = Mock()
    cuda.max_memory_allocated.return_value = 101
    cuda.max_memory_reserved.return_value = 202
    torch = SimpleNamespace(cuda=cuda, inference_mode=Mock(side_effect=nullcontext))
    monkeypatch.setattr(inference, "require_cuda", lambda: torch)
    return torch


def example(example_id=1, query="ask", names=("lookup",), calls=("lookup",), length=30):
    return {
        **to_chat(
            {
                "id": example_id,
                "query": query,
                "tools": [
                    {"name": name, "description": "tool", "parameters": {}} for name in names
                ],
                "answers": [{"name": name, "arguments": {}} for name in calls],
            }
        ),
        "completion_tokens": length,
    }


@pytest.mark.parametrize("batch_size", [1, 2])
def test_generation_uses_prompt_only_and_slices_padded_width(cuda_mock, batch_size):
    examples = [example("first", "a"), example(2, "longer"), example(8, "xy")]
    seen = []

    def generate(input_ids, attention_mask, **kwargs):
        size, width = input_ids.shape
        assert kwargs == {
            "do_sample": False,
            "num_beams": 1,
            "num_return_sequences": 1,
            "max_new_tokens": MAX_NEW_TOKENS,
            "pad_token_id": 0,
            "use_cache": True,
            "return_dict_in_generate": False,
        }
        expected_lengths = [1, 6, 2][len(seen) : len(seen) + size]
        assert attention_mask == [[0] * (width - n) + [1] * n for n in expected_lengths]
        suffixes = [
            [32, 65, 3, 0],
            [66, 66, 66, 4],
            [67] * MAX_NEW_TOKENS,
        ][len(seen) : len(seen) + size]
        seen.extend(suffixes)
        return Generated([[88] * width + suffix for suffix in suffixes])

    model = SimpleNamespace(
        device="cuda:0",
        config=SimpleNamespace(max_position_embeddings=512),
        generation_config=SimpleNamespace(eos_token_id=[3, 4]),
        generate=generate,
    )
    predictions, performance = inference.generate_predictions(
        model,
        Tokenizer(),
        examples,
        batch_size=batch_size,
    )
    assert [row["id"] for row in predictions] == ["first", 2, 8]
    assert [row["prediction"] for row in predictions] == [" A", "BBB", "C" * MAX_NEW_TOKENS]
    assert [row["generated_tokens"] for row in predictions] == [3, 4, MAX_NEW_TOKENS]
    assert [row["eos_token_id"] for row in predictions] == [3, 4, None]
    assert performance["termination_counts"] == {"eos": 2, "max_new_tokens": 1}
    assert performance["generated_tokens"] == MAX_NEW_TOKENS + 7
    assert performance["peak_cuda_allocated_bytes"] == 101
    assert performance["peak_cuda_reserved_bytes"] == 202
    assert len(performance["batches"]) == (3 if batch_size == 1 else 2)
    assert performance["inference_seconds"] >= performance["generation_seconds"] >= 0
    cuda_mock.inference_mode.assert_called_once_with()
    cuda_mock.cuda.reset_peak_memory_stats.assert_called_once_with("cuda:0")


def test_context_overflow_fails_before_generation(cuda_mock):
    model = SimpleNamespace(
        device="cuda:0",
        config=SimpleNamespace(max_position_embeddings=MAX_NEW_TOKENS + 1),
        generation_config=SimpleNamespace(eos_token_id=3),
        generate=Mock(),
    )
    with pytest.raises(ValueError, match="exceeding the model context"):
        inference.generate_predictions(model, Tokenizer(), [example()])
    model.generate.assert_not_called()


def test_missing_cuda_fails_without_loading_model(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda=None)))
    with pytest.raises(RuntimeError, match="CUDA-enabled PyTorch"):
        modeling.load_model()


@pytest.mark.parametrize(("native_bf16", "adapter"), [(True, False), (False, True)])
def test_loader_pins_revisions_and_device(monkeypatch, tmp_path, native_bf16, adapter):
    import sys

    cuda = Mock()
    cuda.get_device_properties.return_value = SimpleNamespace(
        major=8,
        minor=0,
        name="GPU",
        total_memory=1024,
    )
    cuda.device.return_value = nullcontext()
    cuda.is_bf16_supported.return_value = native_bf16
    device = SimpleNamespace(index=0)
    torch = SimpleNamespace(
        cuda=cuda,
        bfloat16="bfloat16",
        float16="float16",
        device=Mock(return_value=device),
        version=SimpleNamespace(cuda="12.8"),
    )
    monkeypatch.setattr(modeling, "require_cuda", lambda: torch)
    base = Mock(config=SimpleNamespace(use_cache=False))
    adapted = Mock(config=SimpleNamespace(use_cache=False))
    tokenizer = SimpleNamespace(pad_token_id=0)
    transformers = SimpleNamespace(
        AutoModelForCausalLM=Mock(),
        AutoTokenizer=Mock(),
        BitsAndBytesConfig=Mock(),
    )
    transformers.AutoModelForCausalLM.from_pretrained.return_value = base
    transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    peft = SimpleNamespace(PeftModel=Mock())
    peft.PeftModel.from_pretrained.return_value = adapted
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", peft)
    if adapter:
        (tmp_path / "adapter_config.json").write_text('{"peft_type": "LORA"}')
    model, actual_tokenizer, hardware = modeling.load_model(tmp_path if adapter else None)

    dtype = "bfloat16" if native_bf16 else "float16"
    transformers.BitsAndBytesConfig.assert_called_once_with(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        MODEL_ID,
        revision=MODEL_REVISION,
        padding_side="left",
    )
    transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=dtype,
        device_map={"": 0},
        quantization_config=transformers.BitsAndBytesConfig.return_value,
    )
    cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
    if adapter:
        peft.PeftModel.from_pretrained.assert_called_once_with(
            base,
            str(tmp_path.resolve()),
            is_trainable=False,
        )
        assert model is adapted
    else:
        peft.PeftModel.from_pretrained.assert_not_called()
        assert model is base
    model.eval.assert_called_once_with()
    assert model.config.use_cache and actual_tokenizer is tokenizer
    assert hardware["compute_dtype"] == dtype


def test_scoring_keeps_raw_text_and_counts_subsets():
    prompt_names, call_names = evaluate.training_tool_names(
        [
            example(names=("lookup", "distractor")),
        ]
    )
    examples = [
        example(1, names=("distractor",), calls=("distractor",)),
        example(2, names=("unseen", "unseen", "lookup"), calls=("unseen", "unseen"), length=257),
    ]
    text = examples[0]["completion"][0]["content"]
    fenced = chr(96) * 3
    predictions = [
        {"id": 1, "prediction": f"{fenced}json\n{text}\n{fenced}"},
        {"id": 2, "prediction": examples[1]["completion"][0]["content"]},
    ]
    rows, summary = evaluate.score_predictions(
        predictions,
        examples,
        train_prompt_names=prompt_names,
        train_call_names=call_names,
    )
    assert [row["id"] for row in rows] == [1, 2]
    assert rows[0]["strict"]["json_valid"] == 0
    assert rows[0]["reference_compatible"]["exact_match"] == 1
    assert rows[0]["subsets"]["reference_tools_unseen_in_training_prompts"] == "none"
    assert rows[0]["subsets"]["reference_tools_unseen_in_training_calls"] == "any"
    assert rows[1]["subsets"] == {
        "calling_scenario": "repeated_single_tool",
        "distractor_tool_names": "present",
        "reference_tools_unseen_in_training_prompts": "any",
        "reference_tools_unseen_in_training_calls": "any",
        "available_tool_definitions": "3",
        "reference_completion_tokens": "257+",
    }
    assert summary["strict"]["exact_match"] == 0.5
    unseen = summary["subsets"]["reference_tools_unseen_in_training_calls"]["any"]
    assert unseen["strict"]["n_examples"] == 2


@pytest.mark.parametrize(
    ("prediction_ids", "example_ids", "message"),
    [
        ([1], [1, 2], "counts differ"),
        ([2, 1], [1, 2], "ID mismatch"),
        ([True], [1], "ID mismatch"),
        ([1, 1], [1, 1], "Duplicate evaluation ID"),
    ],
)
def test_scoring_rejects_misaligned_predictions(prediction_ids, example_ids, message):
    with pytest.raises(ValueError, match=message):
        evaluate.score_predictions(
            [{"id": idx, "prediction": "[]"} for idx in prediction_ids],
            [example(idx) for idx in example_ids],
            train_prompt_names=set(),
            train_call_names=set(),
        )


def test_cli_saves_predictions_before_scoring_and_refuses_overwrite(monkeypatch, tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    output = tmp_path / "run"
    row = example(99)
    evaluate.write_jsonl(prepared / "validation.jsonl", [row, example(98)])
    evaluate.write_jsonl(prepared / "train.jsonl", [example(1)])
    evaluate.write_json(
        prepared / "meta.json",
        {
            "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
            "dataset": {"id": DATASET_ID, "revision": DATASET_REVISION},
            "splits": {"validation": {"n_examples": 2}, "train": {"n_examples": 1}},
            "config": {},
        },
    )
    model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=512),
        generation_config=SimpleNamespace(eos_token_id=3),
    )
    tokenizer = SimpleNamespace(pad_token_id=0, padding_side="left")
    load_model = Mock(return_value=(model, tokenizer, {"gpu_name": "mock"}))
    predictions = [{"id": 99, "prediction": row["completion"][0]["content"]}]
    generation = Mock(return_value=(predictions, {"inference_seconds": 1}))
    score_predictions = evaluate.score_predictions

    def score_from_disk(rows, *args, **kwargs):
        assert evaluate.read_jsonl(output / "predictions.jsonl") == rows
        return score_predictions(rows, *args, **kwargs)

    monkeypatch.setattr(evaluate, "PREPARED_DATA_DIR", prepared)
    monkeypatch.setattr(evaluate, "load_model", load_model)
    monkeypatch.setattr(evaluate, "generate_predictions", generation)
    monkeypatch.setattr(evaluate, "score_predictions", score_from_disk)
    argv = ["--limit", "1", "--output-dir", str(output)]
    evaluate.main(argv)
    generation.assert_called_once_with(model, tokenizer, [row], batch_size=1)
    assert json.loads((output / "metrics.json").read_text())["strict"]["exact_match"] == 1
    assert {file.name for file in output.iterdir()} == {
        "experiment.json",
        "predictions.jsonl",
        "performance.json",
        "per_example_metrics.jsonl",
        "metrics.json",
    }
    with pytest.raises(SystemExit) as error:
        evaluate.main(argv)
    assert error.value.code == 2
    load_model.assert_called_once_with(None)
