"""Greedy continuation generation on one CUDA device."""

from collections import Counter
from time import perf_counter

from src.config import MAX_NEW_TOKENS
from src.modeling import require_cuda


def _decode_continuation(tokenizer, tokens, eos_ids):
    for index, token in enumerate(tokens):
        if token in eos_ids:
            tokens = tokens[: index + 1]
            reason = "eos"
            break
    else:
        reason = "max_new_tokens" if len(tokens) == MAX_NEW_TOKENS else "other"

    return {
        "prediction": tokenizer.decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ),
        "generated_tokens": len(tokens),
        "termination": reason,
        "eos_token_id": tokens[-1] if reason == "eos" else None,
    }


def generate_predictions(model, tokenizer, examples, *, batch_size=1):
    """Return ordered predictions and synchronized generation statistics.

    Batch generation times exclude tokenization, transfers, and decoding.
    Generated counts include terminal EOS and exclude padding added after EOS.
    CUDA peak counters cover inference after loading and include resident weights.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    torch = require_cuda()
    device = model.device
    tokenizer.padding_side = "left"
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    context_length = model.config.max_position_embeddings
    predictions = []
    batches = []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    row["prompt"],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for row in batch
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=False,
                return_attention_mask=True,
            )
            padded_width = inputs["input_ids"].shape[1]
            if padded_width + MAX_NEW_TOKENS > context_length:
                raise ValueError(
                    f"Batch starting at example {batch[0]['id']!r} has padded prompt width "
                    f"{padded_width} plus {MAX_NEW_TOKENS} new tokens, exceeding "
                    f"the model context limit of {context_length}."
                )

            inputs = inputs.to(device)
            torch.cuda.synchronize(device)
            batch_started = perf_counter()
            generated = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                return_dict_in_generate=False,
            )
            torch.cuda.synchronize(device)
            batches.append(
                {
                    "n_examples": len(batch),
                    "padded_input_tokens": padded_width,
                    "generation_seconds": perf_counter() - batch_started,
                }
            )
            continuations = generated[:, padded_width:].tolist()
            for row, tokens in zip(batch, continuations, strict=True):
                predictions.append(
                    {
                        "id": row["id"],
                        **_decode_continuation(
                            tokenizer,
                            tokens,
                            eos_ids,
                        ),
                    }
                )
            del inputs, generated

    generation_seconds = sum(batch["generation_seconds"] for batch in batches)
    generated_tokens = sum(row["generated_tokens"] for row in predictions)
    return predictions, {
        "inference_seconds": perf_counter() - started,
        "generation_seconds": generation_seconds,
        "generated_tokens": generated_tokens,
        "generated_tokens_per_second": (
            generated_tokens / generation_seconds if generation_seconds else None
        ),
        "termination_counts": dict(Counter(row["termination"] for row in predictions)),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "batches": batches,
    }
