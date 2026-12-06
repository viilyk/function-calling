import os
from pathlib import Path

# Paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(
    os.environ.get("DATA_DIR", PROJECT_ROOT / "data")
)

OUTPUT_ROOT = Path(
    os.environ.get("OUTPUT_ROOT", PROJECT_ROOT / "outputs")
)

PREPARED_DATA_DIR = DATA_DIR / "prepared"
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
ADAPTER_DIR = OUTPUT_ROOT / "adapter"
EVALUATION_DIR = OUTPUT_ROOT / "evaluation"


# Model and dataset

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DATASET_ID = "Salesforce/xlam-function-calling-60k"
DATASET_REVISION = "26d14ebfe18b1f7b524bd39b404b50af5dc97866"
DATASET_FILENAME = "xlam_function_calling_60k.json"

SEED = 42

N_TRAIN = 5000
N_VAL = 500
N_TEST = 500

MAX_LENGTH = 1024
MAX_NEW_TOKENS = 256


# Conversation format

SYSTEM_PROMPT = (
    "You are a function-calling assistant. Given the available tools, respond with "
    'ONLY a JSON list of calls, each {"name": <tool>, "arguments": {<args>}}. '
    "If nothing applies, respond with []. Tools:\n"
)


# Quantization

LOAD_IN_4BIT = True
QUANT_TYPE = "nf4"
DOUBLE_QUANT = True


# LoRA

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


# Training

EPOCHS = 3
BATCH_SIZE = 8
GRAD_ACCUM = 2

LEARNING_RATE = 2e-4
LR_SCHEDULER = "cosine"
WARMUP_RATIO = 0.03

GRADIENT_CHECKPOINTING = True
COMPLETION_ONLY_LOSS = True

EVAL_STEPS = 100
SAVE_STEPS = 100
