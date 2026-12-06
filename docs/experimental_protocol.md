# Experimental Protocol

## 1. Task Definition

Single-turn function calling with a lightweight language model.

Given a natural language query and a collection of available tool definitions, the model generates a JSON array of function calls containing tool names and arguments.

The initial implementation excludes actual tool execution, multi-turn conversations, and dependent tool calls.

## 2. Dataset and Data Preparation

**Dataset:** Salesforce/xlam-function-calling-60k

Data preparation follows the decisions documented in `notebooks/01_data_audit.ipynb`.

- Preserve original example IDs.
- Validate JSON structures, tool references, and argument names.
- Remove identical tool definitions within examples.
- Preserve conflicting tool definitions.
- Preserve original parameter schemas and reference arguments.
- Remove canonical duplicate examples.
- Exclude input groups with conflicting reference answers.
- Do not apply strict type or required-argument filtering.
- Exclude sequences exceeding 1024 tokens without truncation.

## 3. Dataset Splitting

| Split | Target size |
|---|---:|
| Train | 5000 |
| Validation | 500 |
| Test | 500 |

- Random seed: 42.
- Group examples by stripped query text.
- Prevent query group overlap between splits.
- Preserve unused groups for future training data scaling.
- Keep validation and test sets fixed across experiments.
- Store split assignments and dataset revision.

## 4. Model Configuration

- Base model: Qwen/Qwen2.5-1.5B-Instruct.
- Quantization: 4-bit NF4 with double quantization.
- Conversation format: reference implementation.
- Decoding: greedy.
- Maximum training sequence length: 1024 tokens.
- Maximum generation length: 256 new tokens.

Baseline and fine-tuned models use identical inference configurations.

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Method | SFT with QLoRA |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Epochs | 3 |
| Batch size | 8 |
| Gradient accumulation | 2 |
| Effective batch size | 16 |
| Learning rate | 2e-4 |
| Scheduler | Cosine |
| Warmup ratio | 0.03 |
| Gradient checkpointing | Enabled |
| Completion-only loss | Enabled |
| Evaluation steps | 100 |
| Save steps | 100 |
| Checkpoint selection | Validation loss |
| Seed | 42 |

LoRA target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj.

Physical batch size may be reduced according to GPU memory constraints while maintaining the effective batch size.

## 6. Evaluation

**Primary metric:** Exact Match.

**Secondary metrics:**

- JSON Validity.
- Format Validity.
- Function-name Accuracy.

Exact Match compares multisets of canonical function calls, preserving call multiplicity and argument values while ignoring dictionary key order and call order.

Invalid output formats receive zero Exact Match and Function-name Accuracy.

Reference implementation metrics are additionally reported for contextual comparison.

### Evaluation Subsets

- Calling scenario.
- Presence of distractor tool names.
- Tool familiarity relative to fine-tuning data.
- Number of available tools.
- Reference completion length.

Report the number of examples in each subset.

## 7. Experimental Roadmap

| ID | Experiment |
|---|---|
| E01 | Base model evaluation |
| E02 | QLoRA fine-tuning |
| E03 | Fine-tuned model evaluation |
| E04 | Error analysis |
| E05 | Targeted quality improvements |
| E06 | Quantization comparison |
| E07 | Constrained decoding |
| E08 | Training data scaling (optional) |
| E09 | Tool-disjoint evaluation (optional) |
| E10 | Tool-using assistant (optional) |

Select improvements using validation results. Reserve the test set for final evaluation of selected configurations.

## 8. Reproducibility

Store experiment configurations, dataset and model revisions, split assignments, dependency versions, raw predictions, evaluation results, and hardware information.
