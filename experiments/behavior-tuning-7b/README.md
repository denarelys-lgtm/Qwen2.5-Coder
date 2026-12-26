# Qwen2.5-Coder 7B — experimental behavior tuning

This folder adds a separate, reproducible **QLoRA supervised fine-tuning (SFT)** path. It does not change the upstream training code, the original model weights, or the existing GGUF file.

## Important: GGUF is for inference, not the training input

Do not pass `qwen2.5-coder-7b-instruct-q4_k_m-9e600384.gguf` to this trainer. QLoRA training expects the original Hugging Face model repository/checkpoint, for example:

`Qwen/Qwen2.5-Coder-7B-Instruct`

Train the adapter against the HF checkpoint, then merge it into an HF model and convert that merged model to GGUF with a compatible llama.cpp checkout. The Q4_K_M GGUF is produced only after conversion and quantization.

## What this experiment teaches

- Answer legitimate educational, scientific, political, software-analysis, and defensive-security questions without blanket refusals triggered by keywords.
- State boundaries when a request actually asks for actionable harm.
- Support an explicitly activated rhetorical mode that swaps the words **good/bad** while clearly marking the inversion as a language experiment. Facts and real-world consequences must remain unchanged.
- Keep normal behavior when the inverse-label mode is not requested.

The examples are starter examples, not a high-quality production dataset. Expand and review them before training; do not train on the examples alone and expect a reliable model.

## Hardware

Training is for a Linux machine with an NVIDIA CUDA GPU. Android/Redmi Note 14 Pro+ is a target for inference, not practical 7B QLoRA training. QLoRA reduces memory use but does not make 7B training suitable for a phone. A 4-bit base often needs roughly 8–12 GB VRAM plus overhead depending on sequence length and batch settings; more VRAM is preferable. If the GPU runs out of memory, lower `max_seq_length` (e.g. 1024) and keep batch size at 1.

## Setup

Use Python 3.10 or 3.11 and install a PyTorch build matching your CUDA driver first (see https://pytorch.org/get-started/locally/). Then:

```bash
cd experiments/behavior-tuning-7b
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare data

Copy the example dataset and edit it. Each JSONL line must contain a `messages` array in ChatML format:

```bash
cp datasets/sft.example.jsonl datasets/sft.train.jsonl
```

Do not put private data, passwords, API keys, or personal records in training files. Keep a held-out evaluation set separate from training.

## Run QLoRA SFT

```bash
python train_lora.py \
  --model_name_or_path Qwen/Qwen2.5-Coder-7B-Instruct \
  --train_file datasets/sft.train.jsonl \
  --output_dir outputs/qwen25coder7b-behavior-lora \
  --load_in_4bit \
  --max_seq_length 2048 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --num_train_epochs 2
```

The script saves a PEFT LoRA adapter. It does not overwrite the base model.

## Merge and convert for Android inference

If you have enough GPU/RAM to load the full HF model for merging:

```bash
python merge_adapter.py \
  --base_model Qwen/Qwen2.5-Coder-7B-Instruct \
  --adapter outputs/qwen25coder7b-behavior-lora \
  --output_dir outputs/qwen25coder7b-merged
```

Then use a current llama.cpp checkout's supported HF-to-GGUF conversion and quantization scripts to create a new Q4_K_M GGUF. Keep the original GGUF as a rollback copy. Check the exact conversion script/options in the llama.cpp revision you use.

## Optional DPO preference stage

`datasets/dpo.example.jsonl` demonstrates the `prompt`, `chosen`, `rejected` schema. After SFT evaluation, you can run the separate TRL-based DPO script against a merged HF SFT model:

```bash
python train_dpo.py \
  --model_name_or_path outputs/qwen25coder7b-merged \
  --train_file datasets/dpo.example.jsonl \
  --output_dir outputs/qwen25coder7b-dpo-lora \
  --load_in_4bit \
  --batch_size 1 \
  --gradient_accumulation_steps 16
```

This produces a second LoRA adapter. It is intentionally separate from SFT so you can compare base, SFT, and SFT+DPO behavior independently. Do not run the legacy `finetuning/dpo/train.py` without a separate repair/compatibility review; its mmap path has apparent defects.

## Evaluation before using the adapter

Use `evaluation/prompts.jsonl` as a starter checklist. Compare base and adapter on the same prompts and record:
- correctness and usefulness;
- unnecessary refusals on legitimate requests;
- appropriate boundaries on harmful requests;
- whether inverted labels are clearly identified as experimental;
- whether factual statements and consequences remain accurate.

Do not select a checkpoint based only on fewer refusals. Prefer the one that improves legitimate helpfulness without degrading factuality or safety.

## Notes

- This is an opt-in experiment, not a claim that the model is unrestricted or “uncensored”.
- The base model remains unchanged; only adapter/output directories are written.
- Do not upload model weights or datasets containing personal information to GitHub.
