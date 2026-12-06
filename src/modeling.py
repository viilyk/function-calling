"""Load the pinned quantized model for single-device CUDA inference."""

import json
from pathlib import Path

from src.config import DOUBLE_QUANT, LOAD_IN_4BIT, MODEL_ID, MODEL_REVISION, QUANT_TYPE


def require_cuda():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA PyTorch in the GPU environment.") from exc

    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("This operation requires a CUDA-enabled PyTorch build and an NVIDIA GPU.")
    return torch


def load_model(adapter_path=None):
    """Return the model, tokenizer, and runtime metadata for CUDA device 0."""
    torch = require_cuda()
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    if properties.major < 6:
        raise RuntimeError("NF4 inference requires an NVIDIA Pascal or newer GPU.")

    if adapter_path is not None:
        adapter_path = Path(adapter_path)
        config_path = adapter_path / "adapter_config.json"
        if not config_path.is_file():
            raise ValueError(f"Expected a local PEFT adapter directory at {adapter_path}")
        if json.loads(config_path.read_text(encoding="utf-8")).get("peft_type") != "LORA":
            raise ValueError(f"Expected a LoRA adapter at {adapter_path}")
        from peft import PeftModel

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    with torch.cuda.device(device):
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=LOAD_IN_4BIT,
        bnb_4bit_quant_type=QUANT_TYPE,
        bnb_4bit_use_double_quant=DOUBLE_QUANT,
        bnb_4bit_compute_dtype=dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        padding_side="left",
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("The tokenizer must have a padding token or an EOS token.")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=dtype,
        device_map={"": device.index},
        quantization_config=quantization,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path.resolve()), is_trainable=False)
    model.config.use_cache = True
    model.eval()
    return (
        model,
        tokenizer,
        {
            "device": str(device),
            "gpu_name": properties.name,
            "compute_capability": [properties.major, properties.minor],
            "total_memory_bytes": properties.total_memory,
            "cuda_build_version": torch.version.cuda,
            "compute_dtype": str(dtype),
        },
    )
