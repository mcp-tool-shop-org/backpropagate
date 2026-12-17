---
title: CLI reference
description: Every backprop subcommand and flag.
sidebar:
  order: 8
---

The `backprop` CLI exposes the subcommands below — every flag, every default, and the full exit-code contract. Run `backprop --help` for the complete subcommand list and `backprop <subcommand> --help` for the canonical argparse output of a specific subcommand. A few subcommands (`resume`, `list-runs`, `show-run`, `runs`, `info`, `config`) get mentioned here in passing and are fully covered by `--help` rather than getting a dedicated table.

## Root-parser flags (apply to every subcommand)

These flags are accepted on the root `backprop` parser, BEFORE the subcommand name. They take precedence over the matching `BACKPROPAGATE_LOG_*` env vars when both are set.

| Flag | Default | Description |
|------|---------|-------------|
| `--verbose`, `-v` | off | Show verbose output including unredacted stack traces. Same as `BACKPROPAGATE_DEBUG=1`. |
| `--version`, `-V` | n/a | Print version string and exit. |
| `--log-level` | `INFO` | **v1.4** — one of `DEBUG` / `INFO` / `WARNING` / `ERROR`. Overrides `BACKPROPAGATE_LOG_LEVEL` for this invocation. CLI flag wins when both are set. |
| `--log-format` | `console` | **v1.4** — one of `json` / `console`. `json` emits one JSON object per log record (for log aggregators / `jq` consumers); `console` emits the human-readable structlog rendering. Overrides `BACKPROPAGATE_LOG_JSON`. |
| `--log-file` | unset (stderr only) | **v1.4** — write logs to `PATH` in addition to stderr. Parent directory created if missing. Overrides `BACKPROPAGATE_LOG_FILE`. |

Example: `backprop --log-level=DEBUG --log-format=json train --data my.jsonl --steps 100 2> session.log` emits structured JSON log records to stderr for the whole training run, captured via shell redirection.

## Exit codes (Ship Gate B2)

| Code | Meaning |
|------|---------|
| `0` | Success |
| `1` | User error (bad argument, missing dependency for the chosen subcommand, `--share` without `--auth`) |
| `2` | Runtime error (training failure, GPU failure, export failure) |
| `3` | Partial success (operation ran to completion, some units failed) |

## `backprop train`

Fine-tune an LLM on a dataset.

```bash
backprop train --data my_data.jsonl --model Qwen/Qwen2.5-7B-Instruct --steps 100
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model`, `-m` | `Qwen/Qwen2.5-7B-Instruct` | Model name (HF id or local path). |
| `--data`, `-d` | **required** | Dataset path (JSONL/CSV) or HuggingFace dataset name. |
| `--steps` | `100` | Number of training steps (must be > 0). |
| `--samples` | unset | Maximum samples to use from the dataset (must be > 0). |
| `--batch-size` | `auto` | Per-device batch size. `auto` queries GPU VRAM. |
| `--lr` | `2e-4` | Learning rate (must be > 0). |
| `--lora-r` | unset (the preset's rank) | LoRA rank (must be > 0). Unset, the rank comes from `--lora-preset`: 256, 64 or 16. Setting it turns the automatic preset choice off. |
| `--lora-alpha` | unset (settings `512`) | **1.8.2** — LoRA alpha (scaling); must be > 0. Default is `BACKPROPAGATE_LORA__LORA_ALPHA`. `--mode lora` only. |
| `--lora-dropout` | unset (settings `0.05`) | **1.8.2** — LoRA dropout, `0 <= x < 1`. Default is `BACKPROPAGATE_LORA__LORA_DROPOUT`. `--mode lora` only. |
| `--target-modules` | unset (settings `all-linear`) | **1.8.2** — LoRA target modules for this run only: comma-separated module names (`q_proj,v_proj`) or the literal `all-linear`. Overrides the settings value (and `--lora-preset`'s modules) in both the Unsloth and the transformers loader. Empty entries and names that are not identifiers (dots allowed) exit `1` with `[INPUT_VALIDATION_FAILED]`. `--mode lora` only. |
| `--no-4bit` | off | **1.8.2** — load the base model unquantized (16-bit) for LoRA instead of 4-bit QLoRA. Needs more VRAM (`backprop estimate-vram --no-4bit` shows how much). Ignored with `--mode full`, which already loads unquantized. |
| `--run-name` | unset | **1.8.2** — experiment-tracker run name (W&B / MLflow / TensorBoard) for this run. Default: a generated `backprop-<run_id>`. Has no effect with `--report-to none`. |
| `--no-gradient-checkpointing` | off | **1.8.2** — turn gradient checkpointing off (faster, uses more VRAM). Ignored with `--mode full`, which always checkpoints (a warning is logged). |
| `--gpu-max-temp` | unset | **1.8.2** — stop the run cleanly, saving a checkpoint, when the GPU stays at or above this temperature (C) for 3 consecutive readings taken every 5 s. Range `50`–`105`. Uses the same cooperative stop as the UI Stop button, never a kill. Needs a readable GPU temperature (pynvml or `nvidia-smi`); with none the limit never trips. |
| `--output`, `-o` | `./output` | Output directory. |
| `--no-unsloth` | off | Disable Unsloth even if available. |
| `--report-to` | `auto` | **1.8.2** — experiment tracker: `auto` / `none` / `wandb` / `tensorboard` / `mlflow`. `auto` uses every tracker that is installed, and W&B only when it is logged in (`wandb login` or `WANDB_API_KEY`) or `WANDB_MODE` is `offline` / `disabled`. `none` turns tracking off. Naming `wandb` when it is installed but not logged in stops the run with `CONFIG_INVALID_SETTING` before the model loads. |
| `--lora-preset` | `auto` | One of `auto` / `quality` / `balanced` / `fast`. The LoRA shape. `quality` = rank 256, alpha 512, every linear layer. `balanced` = rank 64, alpha 128, every linear layer (a 7B model on a 16 GB card: about 11 GB at batch 1). `fast` = rank 16, alpha 32, `q_proj` and `v_proj` only. `auto` uses the largest of the three whose estimate fits within 85% of the GPU memory that is free, and says so in the log when it is not `quality`. Giving `--lora-r`, `--lora-alpha` or `--target-modules` turns the automatic choice off. The preset does not change the learning rate. Before 1.8.2 this flag was accepted and had no effect. |
| `--use-dora` | off | Enable DoRA (Weight-Decomposed Low-Rank Adaptation). Rank-8 DoRA ≈ rank-32 LoRA quality, zero inference overhead. Requires `peft>=0.10`. |
| `--no-packing` | (packing ON by default) | Disable sample packing. Default ON gives 1.7-3× throughput; disable only if you hit packing-incompatible behavior. |
| `--init-lora-weights` | `default` | One of `default` / `pissa` / `loftq`. PiSSA + LoftQ recover quality lost during QLoRA quantization at zero runtime cost. |
| `--optim` | auto | Optimizer string. `auto` picks `paged_adamw_8bit` on consumer GPUs (<24GB VRAM), `adamw_torch_fused` otherwise. Override with `adamw_torch` / `paged_adamw_8bit` / `adamw_8bit` etc. |
| `--mode` | `lora` | **v1.4 / v1.7** — one of `lora` / `full`. `lora` (the default) trains a low-rank adapter; `full` updates every weight. The full-FT parameter ceiling is **card-aware** — derived from detected VRAM (16GB→4B, 24GB→5B, 32GB→6B pure-GPU); `--full-ft-offload` lifts it to 7B-class. A model past the ceiling exits `2` with `[RUNTIME_FULL_FT_MODEL_TOO_LARGE]` naming `--full-ft-offload` or `--mode=lora` as the recovery. See [full fine-tuning →](/backpropagate/handbook/full-fine-tuning/) for the VRAM math + the Biderman 2024 / Thinking Machines 2025 citations. |
| `--full-ft-ceiling-billions` | unset | **v1.7** — override the card-aware full-FT parameter ceiling (billions). Default unset = derived from detected VRAM (16GB→4B, 24GB→5B, 32GB→6B on the GPU). With `--full-ft-offload` the measured fit check decides instead, and this override turns a failed fit check into a warning. `--mode full` only. |
| `--full-ft-offload` | off | **v1.7, reworked in v1.7.2** — full fine-tuning with weights and gradients in host RAM (bf16), streamed to the GPU a layer at a time. Qwen2.5-7B measured 5.3 GiB VRAM and 30.8 GiB host RAM at 14.7 s/step. Adafactor with stochastic rounding; plain SFT loop (no packing, masking, intermediate checkpoints or resume). A fit check refuses the run up front if host RAM or VRAM is short. Needs NCCL: Linux / WSL2, not Windows-native (`[DEP_FSDP_UNAVAILABLE]`). `--mode full` only. See [full fine-tuning](/backpropagate/handbook/full-fine-tuning/). |
| `--full-ft-engine` | `default` | **Experimental (1.8.0)** — `default` or `block`. `block` trains one block (a transformer layer, or the embeddings / head) at a time with AdamW while the rest stay frozen on the GPU. It fits a 7B model on a 32 GB card without offload and runs on Windows, but on a GSM8K test it lost to QLoRA at 7B on held-out loss; see [full fine-tuning](/backpropagate/handbook/full-fine-tuning/#experimental-block-coordinate-engine). `--mode full`, `--method sft` only; not with `--full-ft-offload`. |
| `--switch-block-every` | `50` | **Experimental** — optimizer steps each block trains before the next (K). `--full-ft-engine block` only. |
| `--block-order` | `random` | **Experimental** — order blocks are visited: `random`, `ascending` or `descending`. `--full-ft-engine block` only. |
| `--block-writeback` | `stochastic` | **Experimental** — how a block's fp32 weights are written back to bf16 when it is deactivated: `stochastic` or `nearest`. `--full-ft-engine block` only. |
| `--block-freeze-embeddings` | off | **Experimental** — never train the embeddings or output head. At 7B this is what makes the engine fit a 24 GB card. `--full-ft-engine block` only. |
| `--method` | `sft` | **v1.5 / v1.6** — one of `sft` / `orpo` / `simpo` / `kto`. `sft` (the default) is supervised fine-tuning. `orpo`, `simpo`, `kto` are reference-free preference tuning that stay in the SFT VRAM envelope (no separate reference model held in memory). All three are `--mode lora` only. `orpo` (Hong, Lee & Thorne 2024) and `simpo` (Meng et al. 2024, arXiv:2405.14734) take a paired `{chosen, rejected}` (or `{prompt, chosen, rejected}`) dataset; `kto` (Ethayarajh et al. 2024, arXiv:2402.01306) takes an **unpaired** `{prompt, completion, label}` dataset (binary thumbs-up/down — the `label` is a bool). |
| `--orpo-beta` | `0.1` | **v1.5** — ORPO odds-ratio weight (the `lambda` / `beta` in TRL's `ORPOConfig`). Keep > 0. Ignored unless `--method orpo`. |
| `--simpo-beta` | unset (cfg 2.0) | **v1.6** — SimPO reward-scaling `beta` (TRL `CPOConfig`, `loss_type="simpo"`, `cpo_alpha=0` forced). Keep > 0. Ignored unless `--method simpo`. |
| `--simpo-gamma` | unset (cfg 1.0) | **v1.6** — SimPO target reward margin `gamma` (absolute; = `beta`×0.5 ratio by default). Keep > 0; a `gamma/beta` ratio > 1 risks degeneration (warns). SimPO's LR auto-lowers to `1e-6` (clamped + warned if you set ≥ `1e-5` — high LR makes SimPO repetitive). Ignored unless `--method simpo`. |
| `--kto-beta` | unset (cfg 0.1) | **v1.6** — KTO reward-scaling `beta` (TRL `KTOConfig`). Keep > 0. KTO uses the frozen LoRA base as its reference, so no second model is loaded (16 GB envelope preserved). LR auto-lowers to `1e-6` (clamped if ≥ `5e-6`). Ignored unless `--method kto`. |
| `--kto-desirable-weight` | unset (cfg 1.0) | **v1.6** — KTO loss weight on desirable (`label=true`) examples. The trainer **auto-balances** desirable/undesirable weights from the dataset's label counts toward a 1:1–4:3 effective ratio (this flag is the starting point, logged at preflight). Keep > 0. Ignored unless `--method kto`. |
| `--kto-undesirable-weight` | unset (cfg 1.0) | **v1.6** — KTO loss weight on undesirable (`label=false`) examples; auto-balanced alongside `--kto-desirable-weight`. Keep > 0. Ignored unless `--method kto`. |
| `--fp8` | off | **v1.5; verified on Blackwell in v1.6** — FP8 compute path on Blackwell/Hopper (sm_90+) via torchao, dogfood-verified end-to-end on an RTX 5090 (sm_120). Base weights in float8 (~1.4× throughput, ~60% less base memory); the LoRA adapter stays bf16 and the merge still works. `--mode lora` + `--method sft` only; falls back to bf16 with a warning if unsupported (a broken torchao install raises `RUNTIME_FP8_UNSUPPORTED`). Needs `pip install 'backpropagate[fp8]'`. Sets `BACKPROPAGATE_TRAINING__FP8`. |
| `--use-rslora` | off | **v1.5** — rank-stabilized LoRA scaling (`alpha/sqrt(r)` instead of `alpha/r`). Zero inference cost, still mergeable; the benefit grows with rank (relevant at the rank-256 default). Sets `BACKPROPAGATE_LORA__USE_RSLORA`. |
| `--reasoning-trace` | off | **v1.5 T3.2** — reasoning-trace SFT (R1/QwQ distillation). Keeps the `<think>` chain-of-thought in the SFT target, drops empty / over-long traces (trace-length filtering), and raises the default `max_seq_length` to `8192` (set `BACKPROPAGATE_MODEL__MAX_SEQ_LENGTH` to override). `<think>` is plain text — no special tokens, no embedding resize — so the merged GGUF still exports to Ollama. SFT only (`--method sft`). Sets `BACKPROPAGATE_DATA__REASONING_TRACE`; tune the band with `BACKPROPAGATE_DATA__MIN_TRACE_TOKENS` / `BACKPROPAGATE_DATA__MAX_TRACE_TOKENS`. |
| `--backend` | `auto` | **v1.5 T3.1 (experimental — Apple-Silicon rail BUILT-BUT-UNVERIFIED)** — one of `auto` / `cuda` / `mlx`. The compute rail. `auto` (the default) routes to CUDA on an NVIDIA host and to the MLX rail on an Apple-Silicon Mac with the `[mlx]` extra installed — so existing CUDA rigs are byte-identical. `cuda` forces the CUDA rail; `mlx` forces the Apple-Silicon (`mlx_lm.lora`) rail. **MLX is LoRA SFT only in v1.5** — `--method orpo`, `--mode full`, `--fp8`, and `multi-run` are not supported on the MLX rail and are rejected at construction with `CONFIG_INVALID_SETTING`. Forcing `--backend mlx` on a non-Apple host is unrunnable (`mlx-lm` is macOS + arm64 only) and errors with `CONFIG_INVALID_SETTING`; if the resolved rail is `mlx` but `mlx_lm` is missing the run raises `DEP_MLX_UNAVAILABLE` — install `pip install 'backpropagate[mlx]'`. Sets `BACKPROPAGATE_TRAINING__BACKEND`. The MLX rail is built + unit-tested (mocked) but not yet dogfood-verified on real Apple Silicon as of v1.5 — see the [README MLX note](https://github.com/mcp-tool-shop-org/backpropagate#apple-silicon-mlx--experimental-v15). |

The CLI default aligns with `config.py`'s `ModelConfig.name` as of v1.3 (F-018). Pass `--model unsloth/Qwen2.5-7B-Instruct-bnb-4bit` to opt into the pre-quantized variant, but only with the `[unsloth]` extra installed.

## `backprop multi-run`

Train with multiple short runs and SLAO merging between them.

```bash
backprop multi-run --data my_data.jsonl --runs 5 --steps 100
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model`, `-m` | `Qwen/Qwen2.5-7B-Instruct` | Model name (HF id or local path). Same as `backprop train`. |
| `--data`, `-d` | **required** | Dataset path or HF name. |
| `--runs` | `5` | Number of training runs. |
| `--steps` | `100` | Steps per run. |
| `--samples` | `1000` | Samples per run. The matching Python-API knob is `samples_per_run`. |
| `--merge-mode` | `slao` | One of `slao` / `simple`. |
| `--lr` | unset (`2e-4`) | **1.8.2** — starting learning rate (must be > 0). The sweep still decays it across runs, ending at a quarter of the start (the default `2e-4` → `5e-5` shape). |
| `--batch-size` | `auto` | **1.8.2** — per-device batch size: `auto` or a positive integer. Applies to every run. |
| `--lora-r` | unset (the preset's rank) | **1.8.2** — LoRA rank (must be > 0). Applies to every run. |
| `--lora-alpha` | unset (settings `512`) | **1.8.2** — same as `backprop train`. |
| `--lora-dropout` | unset (settings `0.05`) | **1.8.2** — same as `backprop train`. |
| `--target-modules` | unset (settings `all-linear`) | **1.8.2** — same as `backprop train`. |
| `--no-4bit` | off | **1.8.2** — same as `backprop train`. |
| `--run-name` | unset | **1.8.2** — experiment-tracker run name; run N is reported as `NAME-runN` (`NAME-run1`, `NAME-run2`, ...). Default: a generated `backprop-<run_id>-run-NNN`. |
| `--no-gradient-checkpointing` | off | **1.8.2** — same as `backprop train`. |
| `--gpu-max-temp` | unset | **1.8.2** — same as `backprop train`, but a trip saves the current run and ends the whole session (the runs already merged are kept). |
| `--output`, `-o` | `./output` | Output directory. |
| `--lora-preset` | `auto` | Same as `backprop train`. |
| `--use-dora` | off | Same as `backprop train`. |
| `--no-packing` | (packing ON by default) | Same as `backprop train`. |
| `--init-lora-weights` | `default` | Same as `backprop train`. |
| `--optim` | auto | Same as `backprop train`. |
| `--report-to` | `auto` | **1.8.2** — same as `backprop train`; applies to every run. |
| `--mode` | `lora` | **v1.4** — same `lora` / `full` semantics as `backprop train`. The mode applies to every run in the multi-run loop. Same 4B parameter ceiling + `RUNTIME_FULL_FT_MODEL_TOO_LARGE` gate. |
| `--method` | `sft` | Multi-run trains with SFT only. `orpo`, `simpo` and `kto` are refused with an error (exit 1) until the multi-run backend supports them; through v1.7.2 they were accepted and silently ignored, so the runs trained SFT. For a single preference-tuning run use `backprop train --method ...`. |
| `--merge-strategy` | `qiao_mahdavi` | **v1.5** — per-tensor LoRA merge rule. `qiao_mahdavi` (default) = the v1.4 SLAO merge (behavior-preserving). `linear` = plain weighted average. `ties` = trim + elect-sign + disjoint-merge (uses `--ties-trim`). `dare` = Bernoulli-drop + rescale (uses `--dare-drop-rate`). All stay mergeable with zero inference cost. Applies only with `--merge-mode slao`. |
| `--ties-trim` | `0.2` | **v1.5** — TIES trim quantile in `[0, 1]` (fraction of lowest-magnitude delta params zeroed before the sign election; `0.2` = bottom 20%). Only used with `--merge-strategy ties`. |
| `--dare-drop-rate` | `0.5` | **v1.5** — DARE Bernoulli drop probability in `[0, 1)` (fraction of delta params randomly dropped; survivors rescaled by `1/(1-p)`). Only used with `--merge-strategy dare`. |
| `--dare-seed` | unset | **v1.5** — seed for DARE's local RNG (deterministic drop mask). Default derives from the run. Only used with `--merge-strategy dare`. |
| `--drift-gate` | off | **v1.5** — enable the drift gate: skip a merge whose LoRA-B cosine similarity to the running accumulator falls below `--drift-threshold`, keeping the run as a sibling branch instead of corrupting the merge. |
| `--drift-threshold` | `0.0` | **v1.5** — cosine-similarity floor for the drift gate (range `[-1, 1]`). `similarity < threshold ⇒ branch`. Only consulted when `--drift-gate` is set. |
| `--eval-gate` | off | **v1.5** — enable the eval gate: after each candidate merge, evaluate held-out loss and reject (restore the pre-merge accumulator) if the merge regressed loss past `--eval-max-regression`. Reuses the v1.5 eval seam. |
| `--eval-max-regression` | `0.0` | **v1.5** — tolerated held-out-loss increase for the eval gate (`0.0` = zero-tolerance). A merge whose after-loss exceeds before-loss by more than this is rejected (`RUNTIME_EVAL_GATE_REGRESSED`). Only consulted when `--eval-gate` is set. |
| `--eval-heldout` | unset | **v1.5** — held-out JSONL set for the eval gate. Default reuses the run's reserved last-10% holdout. Only consulted when `--eval-gate` is set. |

## `backprop diff-runs` (v1.3, experimental)

Side-by-side comparison of two completed runs from the on-disk run history. Useful for "did this config tweak actually move the loss" workflows.

```bash
backprop diff-runs <run_id_a> <run_id_b> [--output ./output] [--format {table,json}]
```

| Flag | Default | Description |
|------|---------|-------------|
| `run_id_a` (positional) | **required** | First run_id (or unambiguous prefix). |
| `run_id_b` (positional) | **required** | Second run_id (or unambiguous prefix). |
| `--output`, `-o` | `./output` | Output directory containing `run_history.json`. |
| `--format` | `table` | One of `table` (colorized side-by-side) / `json` (machine-readable). |

Lookup miss raises `InvalidSettingError` naming the run_id + searched dir + next-step suggestions.

## `backprop replay` (v1.3, experimental)

Re-execute a recorded training run with the same model + dataset + hyperparameters. The replay gets a fresh `run_id` (no clobbering of the original) so it can be diffed via `backprop diff-runs`.

```bash
backprop replay <run_id> [--output ./output] [--override KEY=VALUE]
```

| Flag | Default | Description |
|------|---------|-------------|
| `run_id` (positional) | **required** | The run_id to replay (or any unambiguous prefix). |
| `--output`, `-o` | `./output` | Output directory. |
| `--override` | unset | Repeatable `KEY=VALUE`. Override a single hyperparameter (whitelist: `seed`, `learning_rate`, `lr`, `batch_size`, `gradient_accumulation`, `max_steps`, `steps`, `samples`, `lora_r`, `lora_alpha`, `lora_dropout`, `use_dora`, `packing`, `init_lora_weights`, `lora_preset`, `optim`, `mode`). Unknown keys fail loudly. |
| `--json` | off | **v1.4** — emit a JSON payload describing the replay (new `run_id`, the resolved config, each override applied) under a `schema_version` field. Useful for CI flows that need to chain on a previously-recorded run. |

Inherits seed / learning_rate / batch_size / gradient_accumulation / max_steps / lora_r from the recorded entry. Supports both single-run and multi-run session_kinds.

## `backprop export-runs` (v1.3, experimental)

Bulk dump of every run history entry as JSONL (one record per line). Useful for offline analytics, pipeline integration with W&B / MLflow, or attaching a corpus to a support ticket.

```bash
backprop export-runs > runs.jsonl
backprop export-runs --to runs.jsonl --status completed
backprop export-runs | jq '.run_id'
```

| Flag | Default | Description |
|------|---------|-------------|
| `--output`, `-o` | `./output` | Output directory containing `run_history.json`. |
| `--format` | `jsonl` | Today only `jsonl` supported (CSV intentionally not offered — loses nested loss_history shape). |
| `--to` | unset (stdout) | Write to `PATH` instead of stdout. Parent directory created if missing. |
| `--status` | unset (all) | Filter by status before export — one of `running` / `completed` / `failed`. |

Writes to stdout by default so `backprop export-runs | jq ...` works without intermediate files. Banner goes to stderr to keep stdout clean.

## `backprop export`

Export a trained model to LoRA / merged / GGUF.

```bash
backprop export ./output/lora --format gguf --quantization q4_k_m --ollama --ollama-name my-model
```

| Flag | Default | Description |
|------|---------|-------------|
| `model_path` (positional) | **required** | Path to the trained LoRA adapter directory. |
| `--format`, `-f` | `lora` | One of `lora` / `merged` / `gguf` / `ollama-adapter`. **v1.5** `ollama-adapter` registers the LoRA adapter with Ollama UNMERGED on top of `--base-model` (a `FROM`+`ADAPTER` Modelfile + `ollama create`) — no model load, no merge, no quantization. Lighter than the merged-GGUF path and the building block for the adapter shelf (swap adapters on one base by tag). Requires `--base-model`. |
| `--quantization`, `-q` | `q4_k_m` | One of `f16` / `q8_0` / `q5_k_m` / `q4_k_m` / `q4_0` / `q2_k`. |
| `--output`, `-o` | unset | Output directory (defaults to `<model_path>/<format>`). |
| `--ollama` | off | After GGUF export, register with Ollama. |
| `--ollama-name` | unset | Name to use when registering with Ollama. |
| `--base-model` | unset | **v1.5** — base model for `--format ollama-adapter` (an Ollama model name like `llama3.2` or a base-GGUF path). **Required** with `ollama-adapter`; missing it errors with `INPUT_VALIDATION_FAILED` (exit 1). MUST match the adapter's origin base. Ignored by other formats. |
| `--adapter-tag` | unset | **v1.5** — adapter tag for the derived `<base>:<tag>` Ollama model name (`--format ollama-adapter`). Default: a sanitised adapter-dir basename. Lets you shelf sibling adapters on one base (`llama3.2:taskA` / `llama3.2:taskB`). Ignored by other formats. |
| `--hub-token` | unset | HuggingFace Hub token for `--push` flow. Visible to `ps aux` + shell history — prefer `--hub-token-file` or `HF_TOKEN` env var on shared hosts. |
| `--hub-token-file` | unset | Path to a file containing the HF Hub token (mode-0600 recommended). Mutually exclusive with `--hub-token`. Mirrors v1.3 `--auth-file` pattern for keeping credentials off argv. |

## `backprop ollama` (v1.4)

Register / list / unregister local Ollama models without re-exporting. v1.3.x's only path to Ollama was the one-shot `backprop export --ollama --ollama-name <name>` form — operators who had already exported a GGUF (or wanted to undo a registration) had to drop into the upstream `ollama` CLI directly.

```bash
# Register an already-exported GGUF (or LoRA adapter) with the local daemon
backprop ollama register ./output/lora.gguf --name my-finetune

# List currently-registered models (mirrors `ollama list`)
backprop ollama list

# Unregister a model (mirrors `ollama rm`)
backprop ollama rm my-finetune

# List the adapter shelf for a base (v1.5) — the <base>:<tag> variants
# produced by `backprop export --format ollama-adapter`
backprop ollama shelf llama3.2
```

| Verb | Positional / Flag | Description |
|------|-------------------|-------------|
| `backprop ollama register` | `path` (positional), `--name`, `--modelfile` | Register an already-exported GGUF (or a directory containing one) with the local daemon. |
| `backprop ollama list` | — | List currently-registered models (mirrors `ollama list`). |
| `backprop ollama rm` | `name` (positional) | Unregister a model (mirrors `ollama rm`). |
| `backprop ollama shelf` | `base_model` (positional) | **v1.5** — list the adapter variants registered against a base model: every Ollama `<base>:<tag>` model (produced by `backprop export --format ollama-adapter`) that shares the given base. The bare base itself is excluded; the shelf is the adapter VARIANTS you hot-swap by tag. Best-effort over `ollama list`. |

### Adapter shelf (v1.5)

The "adapter shelf" is the set of Ollama models that share one base and differ only by adapter tag — `llama3.2:taskA`, `llama3.2:taskB`, … — each produced by `backprop export --format ollama-adapter --base-model llama3.2 --adapter-tag taskA`. Because the adapter is applied UNMERGED (a `FROM`+`ADAPTER` Modelfile), the base weights are loaded once and only the small rank-`r` adapter differs per tag, so `ollama run llama3.2:taskA` / `ollama run llama3.2:taskB` swap behaviour without re-quantizing a full model each time. `backprop ollama shelf <base>` lists what's currently on a base's shelf.

### Architectural deviation note

`backprop ollama` is the one nested subparser in the otherwise-flat backpropagate CLI. The deviation is intentional and operator-facing: operators who already know `ollama create` / `ollama list` / `ollama rm` get the same grammar one prefix deeper, which matches their muscle memory rather than re-cutting the same operations as flat backpropagate subcommands. The existing `backprop export --ollama --ollama-name <name>` one-shot path stays untouched as the "I just trained, register in one command" surface; the new triad is for the "I already exported earlier, just register" case.

For maintainers: the nesting is the documented exception. Future Ollama-adjacent subcommands (e.g. `backprop ollama pull`, `backprop ollama push-to-registry`) extend the same nested group; non-Ollama subcommands stay flat under the root parser.

### `backprop ollama register`

| Flag | Default | Description |
|------|---------|-------------|
| `path` (positional) | **required** | Path to an already-exported GGUF file OR a LoRA adapter directory. When given a LoRA dir, the subcommand exports to GGUF q4_k_m as a side-effect (same code path as `backprop export --ollama`). |
| `--name` | derived from path basename | Name to register the model under in Ollama. Quoted in `ollama run <name>` afterwards. |
| `--modelfile` | unset | Path to a custom Ollama Modelfile. Default builds a minimal Modelfile from the GGUF path; pass `--modelfile <path>` to use your own template (system prompt, parameters, etc.). |

Exit codes: `0` on successful registration, `1` on user error (path doesn't exist, name collision with `--no-overwrite`), `2` on daemon failure (`DEP_OLLAMA_REGISTRATION_FAILED`).

### `backprop ollama list`

No flags. Enumerates the currently-registered model names by calling the Ollama daemon HTTP API at `localhost:11434`. Exit `0` on success, `2` on daemon unreachable.

### `backprop ollama rm <name>`

Unregister a model. Exit `0` on success, `1` if the model name doesn't exist in the daemon, `2` on daemon unreachable.

## `backprop push`

Push a trained adapter or merged model to the HuggingFace Hub.

```bash
backprop push ./output/lora --repo alice/qwen-finetune
backprop push ./output/lora --repo alice/qwen-finetune --token-file ~/.hf-token
```

| Flag | Default | Description |
|------|---------|-------------|
| `local_path` (positional) | **required** | Path to the trained LoRA adapter or merged model directory. |
| `--repo` | **required** | Target repo (`user/name` or `org/name`). |
| `--token` | unset | HuggingFace Hub token. Visible to `ps aux` + shell history — prefer `--token-file` or `HF_TOKEN` env var on shared hosts. |
| `--token-file` | unset | Path to a file containing the HF Hub token (mode-0600 recommended). Mutually exclusive with `--token`. |
| `--private` | off | Create the repo as private. |
| `--include-base` | off | Push merged model including the base weights (LoRA-only push by default). |
| `--hub-revision` | unset (default branch) | **v1.4** — push to a named branch / revision in the target repo. Plumbed through to `HfApi.upload_folder(revision=...)`. Useful for per-experiment branches or pushing to a `dev` branch for review-before-promote. |
| `--hub-commit-message` | `"Upload model"` | **v1.4** — override the default upload commit subject. Useful for tying a CI-pushed model to the workflow run that produced it (e.g. `--hub-commit-message "ci: $GITHUB_RUN_ID"`). |
| `--verbose`, `-v` | off | Verbose logging during upload. |

## `backprop info`

Print Python / PyTorch / CUDA / GPU details and which optional features are available.

```bash
backprop info
backprop info --json | jq .logging
backprop info --subcommand-tiers
```

| Flag | Default | Description |
|------|---------|-------------|
| `--json` | off | Emit the full info payload as JSON under a `schema_version` field. v1.4 adds a `logging: {level, format, file, has_handler}` block surfacing the active log config (the new root-parser `--log-*` flags feed this). |
| `--subcommand-tiers` | off | **v1.4** — print the `SUBCOMMAND_TIERS` registry (which subcommands are `stable` / `experimental` / `deprecated-prefer-X`). Pair with `--json` to consume the table programmatically. |
| `--env-vars` | off | Print every `BACKPROPAGATE_*` env var the current process is reading. |
| `--error-codes` | off | Print the full `ERROR_CODES` catalog. |

Useful first command after install — confirms the env is wired up before you launch a long training. The `--json` surface makes `backprop info` a one-shot diagnostic for support tickets: `backprop info --json > info.json` captures Python / Torch / CUDA / GPU / logging / feature flags in a structured shape that's safe to attach.

## `backprop config`

View or modify configuration.

```bash
backprop config --show
backprop config --set MODEL__NAME=Qwen/Qwen2.5-7B-Instruct
backprop config --reset
```

| Flag | Default | Description |
|------|---------|-------------|
| `--show` | on | Show the current resolved configuration. |
| `--set KEY=VALUE` | unset | Set a configuration value. |
| `--reset` | off | Reset configuration to defaults. |

## `backprop ui`

Launch the Reflex (Radix UI) web interface.

```bash
backprop ui --port 7862
```

Open the URL the banner prints, `http://127.0.0.1:7862/?token=...`. Without `--auth`, each launch generates a new token, and the UI answers `401` to anything that has neither the token nor the session cookie it sets. `backprop ui` runs Reflex in production mode on that one port: the first start installs the frontend toolchain and builds it, which can take a minute or two; later starts take about 20 seconds. Wait for the `App running at` line. Ctrl+C stops the UI; if Reflex has not exited 10 seconds later, `backprop ui` kills its process tree (a second Ctrl+C skips the wait).

| Flag | Default | Description |
|------|---------|-------------|
| `--port`, `-p` | `7862` | The one port the UI listens on (1..65535). 1.8.0 and earlier also needed `port + 1`. |
| `--host` | `127.0.0.1` | Bind host. Non-loopback values (e.g. `0.0.0.0`, LAN IP) require `--auth user:pass` post-v1.2.0; otherwise the runtime exits `2` with `[RUNTIME_UI_AUTH_NOT_ENFORCED]`. **v1.3:** the value is now actually threaded to the Reflex backend via `--backend-host` (v1.1.0 → v1.2.x silently stayed loopback-only). |
| `--share` | off | Publish via a public tunnel. Requires `--auth user:pass` post-v1.2.0; otherwise the runtime exits `2` with `[RUNTIME_UI_AUTH_NOT_ENFORCED]`. The v1.2.0 FastAPI middleware enforces the credential on every request and the `/_event` WebSocket upgrade. **v1.3:** implemented as a real `cloudflared` tunnel (v1.1.0 → v1.2.x was a silent no-op). Requires `cloudflared` on `PATH` — install from <https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/>. The announced `https://*.trycloudflare.com` URL is added to the auth middleware's Host + Origin allowlist via `BACKPROPAGATE_UI_SHARE_HOST`. The CLI waits up to `BACKPROPAGATE_CLOUDFLARED_TIMEOUT` seconds (default `30`) for the URL to appear. |
| `--auth USER:PASS` | unset | Enable HTTP Basic auth on the Reflex UI. Required when `--share` or non-loopback `--host` is passed. Validated by `validate_auth_shape` — malformed values (missing colon, empty user or pass, etc.) are rejected while the arguments are parsed, with exit code `2`. The Reflex subprocess gets the username and a salted scrypt verifier of the password (`BACKPROPAGATE_UI_AUTH_USER`, `BACKPROPAGATE_UI_AUTH_VERIFIER`), never the password itself (1.8.1+). Inline `--auth` lands in shell history — see `--auth-file` for the shell-history-safe alternative. |
| `--auth-file PATH` | unset | **v1.3+** — read `user:pass` from `PATH` instead of taking `--auth` on the command line. Same shape validation as `--auth`; malformed file content exits `64` with `INPUT_AUTH_INVALID_SHAPE`. Mutually exclusive with `--auth` (passing both exits `64` with the same code). On POSIX, the file mode is checked: a mode wider than `0600` (group / other readable) emits a warning at startup. Create with `printf 'user:pass' > path && chmod 600 path`. Satisfies the `--share` / non-loopback `--host` gate. Recommended for repeat invocations and shell-history-sensitive deployments. See [recipes → --auth-file](/backpropagate/handbook/recipes/#use---auth-file-for-shell-history-safe-auth). |
| `--open-browser` | off | **1.8.2+.** Open your default browser at the startup URL (including the `?token=` link) once the UI accepts connections. Waits up to 3 minutes for the first build. The Microsoft Store tile uses it. |

### `--share` / `--host` require `--auth` (v1.2.0 contract)

The v1.2.0 FastAPI auth middleware (`backpropagate/ui_app/auth.py::basic_auth_transformer`, wired in `ui_app/app.py` via `rx.App(api_transformer=...)`) enforces credentials on every HTTP route and the `/_event` WebSocket upgrade. `--auth user:pass` flows through `validate_auth_shape`; the Reflex subprocess gets the username and a salted scrypt verifier, never the password (1.8.1+). The CLI rails refuse to start in these cases:

- `backprop ui --share` without `--auth` → exits `2` with `[RUNTIME_UI_AUTH_NOT_ENFORCED]`. A public URL with no credentials is the v1.1.x bug closed by [GHSA-f65r-h4g3-3h9h](https://github.com/mcp-tool-shop-org/backpropagate/security/advisories/GHSA-f65r-h4g3-3h9h) (CVSS 9.8, 2026-05-23).
- `backprop ui --host <non-loopback>` without `--auth` → same code (DNS-rebinding defense per CVE-2024-28224 / CVE-2025-49596 lineage).
- `backprop ui --auth user:pass` while the `[ui]` extra is degraded (`ENFORCEMENT_AVAILABLE=False`) → same code.

The refuse-to-start contract is enforced one layer deeper inside `ui_app/app.py` and `rxconfig.py`, so `python -m reflex run` from the package directory also refuses unless the legitimate `backprop ui` bridge has set its bypass env var.

**For remote access without a public URL, SSH port-forwarding stays the lower-friction option:**

```bash
ssh -L 7862:localhost:7862 you@gpu-host
# Then on your laptop, open the banner URL: http://127.0.0.1:7862/?token=...
```

SSH already handles auth, encryption, and audit — the runtime stays bound to `127.0.0.1` on the remote box and only your forwarded tunnel can reach it.

Filesystem writes are sandboxed to `BACKPROPAGATE_UI__OUTPUT_DIR` — see [Environment variables → UI sandbox](/backpropagate/handbook/env-vars/#ui-sandbox-fb-003) for the denylist (refuses `/etc`, `/var/run`, `~/.ssh`, etc. with `UI_OUTPUT_DIR_FORBIDDEN`). Full chain in [the security page → Four-layer defense in depth](/backpropagate/handbook/security/#four-layer-defense-in-depth).

## `backprop validate` (v1.3)

Pre-flight a dataset's format + content **before** kicking off a multi-hour training run. Thin wrapper over `backpropagate.datasets.validate_dataset`.

```bash
backprop validate my_data.jsonl
backprop validate my_data.jsonl --format sharegpt --max-errors 50
```

| Flag | Default | Description |
|------|---------|-------------|
| `dataset` (positional) | **required** | Path to the JSONL dataset to validate. |
| `--format` | `auto` | Format hint: `auto` / `sharegpt` / `alpaca` / `openai` / `raw`. Default auto-detects from the first row. |
| `--max-errors` | `100` | Maximum errors to collect before stopping (saves time on a thoroughly-broken dataset). |
| `--max-samples` | unset (all) | Maximum samples to validate (caps reads at `max_samples * 2` so a 100 GB file doesn't OOM during validation). |
| `--json` | off | **v1.4** — emit a JSON payload (`dataset`, `format_detected`, `total_samples`, `errors[]`) under a `schema_version` field instead of the human-readable banner. Useful for CI consumers and `jq` pipelines. |

Exit codes: `0` on clean validation, `1` on input problem (missing file / unreadable / bad encoding), `65` (`EX_DATAERR`) on detected validation errors.

## `backprop data report` (v1.5)

Dataset-quality report — duplicate clusters, length/format outliers, optional train/test contamination against a held-out split, format-validity, and a token-length distribution. Reads the JSONL file directly (no HuggingFace download, no torch), so it is safe to run as a pre-flight in CI. The advisory report becomes a **gate** when you pass any `--fail-*` flag (or `--strict`).

`data` is the second nested subparser in the otherwise-flat CLI (after `ollama`); the dataset-quality surface is grouped under a noun so future verbs (`data dedupe`, `data split`) extend the same group rather than sprinkling flat verbs at the root. `backprop validate` stays flat (it pre-dates this grouping); the new quality *report* lives under `data report` as the first of a family.

```bash
# Advisory report (human summary)
backprop data report my_data.jsonl

# Contamination check against a held-out split
backprop data report my_data.jsonl --against heldout.jsonl

# CI gate: fail if >10% near-duplicates or any contamination
backprop data report my_data.jsonl --fail-on-dups 0.1 --fail-on-contamination 0.0 --json
```

| Flag | Default | Description |
|------|---------|-------------|
| `dataset` (positional) | **required** | Path to the JSONL dataset to analyze. |
| `--format` | `auto` | Format hint: `auto` / `sharegpt` / `alpaca` / `openai` / `raw`. `auto` detects from the first row. |
| `--against` | unset | Path to a held-out JSONL split to check the main dataset for train/test contamination against. |
| `--max-samples` | unset (all) | Maximum samples to analyze. Caps reads on huge files. |
| `--dup-threshold` | `0.9` | Similarity threshold in `[0, 1]` above which two samples count as near-duplicates. Validated by `_unit_float`. |
| `--fail-on-dups` | unset | Gate: fail (exit `65`) if the near-duplicate **rate** exceeds this fraction in `[0, 1]` (e.g. `0.1` for 10%). Omit to stay advisory. |
| `--fail-on-contamination` | unset | Gate: fail (exit `65`) if the contamination rate against `--against` exceeds this fraction in `[0, 1]`. Omit to stay advisory. |
| `--max-outlier-rate` | unset | Gate: fail (exit `65`) if the length/format-outlier rate exceeds this fraction in `[0, 1]`. Omit to stay advisory. |
| `--strict` | off | Promote a WARN verdict to FAIL (exit `65`). For strict CI gates. |
| `--json` | off | Emit the report as JSON (`schema_version` + the `DataQualityReport` fields, including `verdict` and `failed_thresholds`) instead of the human summary. |

Exit codes: `0` advisory run or all gates passed / clean; `1` on bad input (dataset missing / is a directory / not UTF-8 / unreadable, or `--against` was passed but its file is missing); `65` (`EX_DATAERR`) when a `--fail-*` / `--strict` gate trips **or** the dataset has zero parseable rows. A tripped gate stamps `INPUT_DATASET_REPORT_THRESHOLD` into the structured log so the failure is greppable.

## `backprop data split` (v1.6)

Deterministically split a JSONL dataset into a train file and a held-out file — the missing half of the eval/contamination workflow (`backprop data report --against` and `backprop eval --heldout` both assume you already *have* a held-out split). Pure file I/O (no torch, no download); the second verb under the `data` noun group.

```bash
# 10% held-out, default output names (<stem>.train.jsonl / <stem>.heldout.jsonl)
backprop data split my_data.jsonl

# Explicit ratio + seed + output paths
backprop data split my_data.jsonl --heldout-ratio 0.2 --seed 7 --out-train train.jsonl --out-heldout heldout.jsonl
```

| Flag | Default | Description |
|------|---------|-------------|
| `dataset` (positional) | **required** | Path to the JSONL dataset to split. |
| `--heldout-ratio` | `0.1` | Fraction in `(0, 1)` to route to the held-out file (validated by `_unit_float`). The split always leaves ≥ 1 row on each side. |
| `--seed` | `0` | Seed for the deterministic shuffle (a local RNG — same seed → same split, never touches global state). |
| `--out-train` | unset (-> `<stem>.train.jsonl`) | Output path for the training split. |
| `--out-heldout` | unset (-> `<stem>.heldout.jsonl`) | Output path for the held-out split. |

Exit codes: `0` on success (prints `n_train` / `n_heldout`); `1` on bad input (dataset missing / a directory / empty, or `--heldout-ratio` out of range / too few rows — surfaces `CONFIG_INVALID_SETTING` from `split_dataset`).

## `backprop generate` (v1.6)

Ad-hoc "did my fine-tune actually work?" generation against a trained adapter **path** — no recorded run_id, no GGUF export, no Ollama round-trip needed. Reuses the eval harness's generation primitive; the base model is inferred from the adapter's `adapter_config.json` when `--base` is omitted. Cheap user-error checks (missing path, unresolvable base) run *before* the torch import.

```bash
# One completion, base inferred from the adapter
backprop generate ./output/lora "Summarize: the cat sat on the mat."

# Three samples against an explicit base
backprop generate ./output/lora "Write a haiku about gradients" --base Qwen/Qwen2.5-7B-Instruct -n 3 --temperature 0.8
```

| Flag | Default | Description |
|------|---------|-------------|
| `adapter_path` (positional) | **required** | Path to a trained LoRA adapter directory (the `--output` of a `backprop train` run). |
| `prompt` (positional) | **required** | The prompt to generate from. |
| `--base` | unset (inferred) | Base model id/path. Default: read `base_model_name_or_path` from the adapter's `adapter_config.json`. Required (else `INPUT_VALIDATION_FAILED`) if the adapter doesn't record it. |
| `--max-new-tokens` | `128` | Max new tokens per completion. |
| `--num`, `-n` | `1` | Number of completions to produce. |
| `--temperature` | `0.7` | Sampling temperature. |
| `--seed` | `0` | Generation seed (determinism). |

Exit codes: `0` on success; `1` on user error (adapter path missing / not a directory / base unresolvable — `INPUT_VALIDATION_FAILED`); `2` if model load / generation crashes.

## `backprop eval` (v1.5)

Lightweight post-train eval harness — held-out loss + perplexity + N sample generations against a fixed prompt set, with an optional before/after diff (`--vs`) and an **eval-gate** (`--gate-against`) that backstops continual-merge / SLAO campaigns. Flat top-level subcommand, modeled on `diff-runs`. Imports the (torch-heavy) eval engine lazily, after the cheap run-resolution checks, so a typo'd run_id fails fast without loading a model.

```bash
# Evaluate one run
backprop eval <run_id> --output ./output

# Before/after diff between two runs
backprop eval <run_id> --vs <baseline_run_id>

# Gate: reject if <run_id> regressed the held-out metric vs the baseline
backprop eval <run_id> --gate-against <baseline_run_id> --max-regression 0.0
```

| Flag | Default | Description |
|------|---------|-------------|
| `run_id` (positional) | **required** | The run_id to evaluate (or any unambiguous prefix). |
| `--vs` | unset | Second run_id to evaluate and diff against (before/after comparison). If both `--vs` and `--gate-against` are passed, `--gate-against` wins. |
| `--gate-against` | unset | Baseline run_id to gate against. Evaluates both runs and runs the eval-gate; exits `65` if the evaluated run regressed beyond `--max-regression`. |
| `--output`, `-o` | `./output` | Output directory containing `run_history.json`. |
| `--heldout` | unset | Path to a held-out JSONL split for the held-out-loss metric. Default: the harness re-splits the run's recorded dataset (with a loud WARN that overlap is possible). |
| `--prompts` | unset | Path to a fixed prompt set (one prompt per line, or JSONL `{"prompt": ...}`). Default: the harness's built-in prompt set. |
| `--num-samples`, `-n` | `5` | Number of sample generations to produce. |
| `--max-new-tokens` | `128` | Max new tokens per sample generation. |
| `--max-regression` | `0.0` | Maximum tolerated regression for `--gate-against` (`0.0` = any regression rejects). Raise to allow a small regression. |
| `--seed` | `0` | Random seed for the re-split + generation determinism. |
| `--metric` | unset (loss only) | **v1.6** — deterministic, judge-free task metric to compute against `--references`. Repeatable. One of `normalized_exact_match` / `token_f1` / `contains` / `regex` / `pass_rate` (`pass_rate` runs generated code and needs `--allow-code-exec`) (default pair `normalized_exact_match` + `token_f1` when `--references` is given without `--metric`). Populates `EvalResult.task_metrics` + a bootstrap `metric_ci`. No LLM judge. |
| `--references` / `--eval-set` | unset | **v1.6** — JSONL of `{prompt, reference}` (or `{prompt, references:[...]}`) rows scored by `--metric`. Without it, eval stays loss + perplexity + generations as before. |
| `--allow-code-exec` | off | Required for `--metric pass_rate`, which **runs the model's generated code on this machine**. Each sample runs in a separate Python process with a timeout, a stripped environment, a temporary working directory and (on Linux/macOS) CPU, memory and file-size limits. It is **not a sandbox**: the code runs as your user, with your file and network access. Same as `BACKPROPAGATE_ALLOW_CODE_EVAL=1`. Without it, `pass_rate` fails with `INPUT_VALIDATION_FAILED` before the model loads. |
| `--code-exec-timeout` | unset | Seconds each `pass_rate` sample may run; unset means 10. A sample that runs longer is killed and scores 0. |
| `--gate-metric` | unset | **v1.6** — task metric(s) the eval-gate must not regress, *in addition to* held-out loss (the gate is now a conjunction — loss non-regress AND each gated metric non-regress beyond a noise band, comparing the delta to the bootstrap CI rather than zero). Repeatable. Warns when the held-out set is underpowered (`eval_n < 100`). |
| `--json` | off | Emit the eval outcome (single / diff / gate) as JSON under a `schema_version` field for CI consumers (now includes `task_metrics`, `eval_n`, `metric_ci`). |

Exit codes: `0` the eval ran (and, with `--gate-against`, the gate ACCEPTED); `1` run-not-found (eval target / `--vs` / `--gate-against`) or `--heldout` / `--prompts` could not be resolved / read; `65` (`EX_DATAERR`) when `--gate-against` tripped — the run regressed beyond `--max-regression` (stamps `RUNTIME_EVAL_GATE_REGRESSED`). An eval that crashes inside the engine surfaces via the catch-all: `RUNTIME_EVAL_FAILED` → `2`, CUDA OOM → `137`, Hub failure → `69`.

## `backprop estimate-vram` (v1.3)

Print a small table of recommended batch sizes given the currently-visible GPU VRAM (or an override) and a model name. The math mirrors `Trainer._detect_batch_size`'s tier heuristic — the same one that fires automatically when `--batch-size auto` is used.

```bash
backprop estimate-vram                                       # uses the local GPU
backprop estimate-vram Qwen/Qwen2.5-7B-Instruct
backprop estimate-vram --vram-gb 24                          # simulate a 24 GB card
backprop estimate-vram --json                                # machine-readable
```

| Flag | Default | Description |
|------|---------|-------------|
| `model` (positional) | `Qwen/Qwen2.5-7B-Instruct` | Model name (used only for the printed header — VRAM tiers are model-agnostic). |
| `--vram-gb` | unset (auto-detect) | Override the detected VRAM (in GB) so you can simulate the table for a card you don't currently have. Default: query the primary CUDA device. Range: `(0, 512]`. |
| `--no-4bit` | off | **1.8.2** — estimate with an unquantized (16-bit) base model instead of the default 4-bit QLoRA base, matching `backprop train --no-4bit`. Also triggers the per-config estimate. |
| `--target-modules TEXT` | all-linear | **1.8.2** — LoRA target modules for the per-config estimate (`q_proj,v_proj`, or `all-linear`), matching `backprop train --target-modules`. Sizes the adapter. |
| `--calibrate` | off | **1.8.2** — measure this model's training memory on the GPU that is running, and store it. Runs a few very short real training probes (batch 1-2, up to 1,024 tokens), each only if it is predicted to fit, with the process capped below the free VRAM so an overrun fails cleanly. Later estimates for this model on this GPU use the measurement (shown as `source: measured`). Uses `--mode` and `--no-4bit`. Exit `2` with `RUNTIME_VRAM_CALIBRATION_FAILED` if nothing could be measured. |
| `--no-calibration` | off | **1.8.2** — ignore a stored measurement and use the built-in formula. `--vram-gb` does this too, since a measurement belongs to the GPU it was made on. |
| `--no-gradient-checkpointing` | off | **1.8.2** — estimate LoRA activations without gradient checkpointing (every layer's activations kept), matching `backprop train --no-gradient-checkpointing`. Ignored with `--mode full`, which always checkpoints. |
| `--json` | off | Emit the table as JSON for CI / scripting consumers. The payload carries `quantize_base` (`true` for the default 4-bit base, `false` with `--no-4bit`). |

Useful before starting a long training run on a card you haven't profiled, or while sizing infra spend.

## `backprop colab`

Generate, execute, and merge horizontal Google Colab Compute Units (`colab-runner >= 0.4.0`) fine-tuning workspaces. Defaults to `T4` (`fp16` 4-bit QLoRA on `sm_75`, `pool_ceiling = 2`) for **`2x T4` horizontal task sharding** and guards Standard-only shapes (`L4` / `G4`).

```bash
# Plan a 2x T4 sharded QLoRA sweep ($0.00)
backprop colab plan --model Qwen/Qwen2.5-7B-Instruct --dataset data.jsonl --seeds 42,43 --out ./colab-run

# Dry-run or local CPU verify via colab-runner ($0.00)
backprop colab run --out ./colab-run --dry
backprop colab run --out ./colab-run --local-cpu

# Deterministically merge collected shard outputs
backprop colab merge --out ./colab-run
```

### `backprop colab plan`

| Flag | Default | Description |
|------|---------|-------------|
| `--model`, `-m` | **required** | Model name or local path to fine-tune. |
| `--data`, `--dataset`, `-d` | **required** | Training dataset path or HuggingFace repo ID. |
| `--out`, `-o` | `./colab-run` | Output workspace directory (`colab-window.toml`, `jobs.json`, `run_backprop_shard.py`, `shard_plan.json`). |
| `--seeds` | `42,43` | Comma-separated seed list to shard horizontally across workers. |
| `--card` | `T4` | Colab card (`T4`, `L4`, `A100`, `G4`, `CPU`). `T4` auto-selects `fp16` 4-bit QLoRA (`sm_75`). |
| `--shape` | unset (card default) | Runtime shape (`standard` or `high-mem`; Standard-only cards downgrade safely). |
| `--shards` | unset (auto) | Total horizontal shards (`min(len(seeds), pool_ceiling)`). |
| `--workers` | unset (card ceiling) | Concurrent Colab VMs (clamped to the card's pool ceiling, e.g. `2` for `T4`). |
| `--cap` | `4.0` | Total Compute Units (CU) budget cap across all shards. |
| `--max-rate` | unset (card rate) | Launch-time CU/hr rate ceiling. |
| `--wall-s` | `3600` | Per-shard wall-clock timeout in seconds (`>= 60`). |
| `--steps` | `100` | Training steps per shard job. |
| `--lora-r` | `16` | LoRA rank per shard job. |
| `--json` | off | Print the shard plan JSON to stdout. |

### `backprop colab run`

| Flag | Default | Description |
|------|---------|-------------|
| `--spec` | unset (`<out>/colab-window.toml`) | Path to a generated `colab-window.toml` manifest. |
| `--out`, `-o` | `./colab-run` | Workspace directory containing `colab-window.toml` and `shards/`. |
| `--card` | `T4` | Colab card override (`T4`, `L4`, `A100`, `G4`, `CPU`). |
| `--shape` | unset (card default) | Runtime shape (`standard` or `high-mem`). |
| `--shards` | `2` | Total shards to execute. |
| `--workers` | unset (card ceiling) | Concurrent worker VMs. |
| `--cap` | `4.0` | Total CU cap across the shard pool. |
| `--max-rate` | unset | Optional launch-time CU/hr ceiling. |
| `--wall-s` | unset | Optional per-shard wall-clock limit in seconds. |
| `--dry` | off | Validate spec and print the shard execution plan at `$0.00`. |
| `--local-cpu` | off | Execute the shard worker locally on CPU at `$0.00`. |
| `--resume` | off | Resume an interrupted shard run via `colab_runner shard run --resume`. |
| `--json` | off | Print the run summary JSON to stdout. |

### `backprop colab merge`

| Flag | Default | Description |
|------|---------|-------------|
| `--out`, `-o` | `./colab-run` | Workspace directory containing `shards/shard_*/outputs/`. |
| `--merged-out` | unset (`<out>/merged_shards.jsonl`) | Destination path for the deduplicated, deterministically sorted JSONL output. |
| `--json` | off | Print the merge receipt JSON to stdout. |

## See also

- [Error codes](/backpropagate/handbook/error-codes/) — what each structured code means.
- [Environment variables](/backpropagate/handbook/env-vars/) — every `BACKPROPAGATE_*` override.
- [Troubleshooting](/backpropagate/handbook/troubleshooting/) — symptoms-first index.
