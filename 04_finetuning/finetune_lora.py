"""
04_finetuning/finetune_lora.py
------------------------------
LoRA fine-tuning of Llama-3 8B Instruct (or Qwen2.5-7B-Instruct as fallback)
on CUPE phoneme sequences for binary bonafide/spoof classification.

Approach: generative SFT (instruction → model generates "bonafide" or "spoof").
This preserves the instruction-tuned model's language understanding while
teaching it which phoneme patterns signal synthesis artifacts.

Environment: EURECOM JupyterHub, GH200 MIG 2g.36gb (36 GB VRAM).

Usage:
    python 04_finetuning/finetune_lora.py
    python 04_finetuning/finetune_lora.py --model Qwen/Qwen2.5-7B-Instruct
    python 04_finetuning/finetune_lora.py --dry-run   # check shapes, no training
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# ---------------------------------------------------------------------------
# Paths (all relative to repo root; adjust if needed)
# ---------------------------------------------------------------------------
REPO_ROOT       = Path(__file__).resolve().parent.parent
SEQUENCES_PATH  = REPO_ROOT / "results/phonemes/cupe_sequences_100.json"
TRAIN_SAVE_PATH = REPO_ROOT / "02_dataset_preparation/data/train_files.json"
TEST_SAVE_PATH  = REPO_ROOT / "02_dataset_preparation/data/test_files.json"
OUTPUT_DIR      = REPO_ROOT / "results/finetuned"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_MODEL   = "meta-llama/Meta-Llama-3-8B-Instruct"
FALLBACK_MODEL  = "Qwen/Qwen2.5-7B-Instruct"
SEED            = 42
MAX_SEQ_LEN     = 512      # phoneme sequences are short; increase if needed
NUM_EPOCHS      = 5
BATCH_SIZE      = 4        # per-device; GH200 can handle larger, but keep conservative
GRAD_ACCUM      = 4        # effective batch = 16
LEARNING_RATE   = 2e-4
LORA_R          = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05


# ===========================================================================
# 1. DATASET UTILITIES
# ===========================================================================

def load_sequences(path: Path) -> dict:
    """Load CUPE sequences JSON. Returns {fname: {true_label, cupe_sequence, ...}}."""
    with open(path) as f:
        data = json.load(f)
    print(f"[data] Loaded {len(data)} sequences from {path}")
    return data


def save_train_manifest(train_data: dict):
    """
    Save train_files.json for reproducibility.
    All 100 extracted utterances are used for training.
    The test set (10 utterances) is managed separately by:
        02_dataset_preparation/prepare_test_set.py
    which selects held-out utterances from the TSV pool not already in this 100.
    """
    TRAIN_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAIN_SAVE_PATH, "w") as f:
        json.dump(train_data, f, indent=2)
    n_b = sum(1 for v in train_data.values() if v["true_label"] == "bonafide")
    n_s = sum(1 for v in train_data.values() if v["true_label"] == "spoof")
    print(f"[data] Train: {len(train_data)} utterances ({n_b} bonafide, {n_s} spoof)")
    print(f"[data] train_files.json saved → {TRAIN_SAVE_PATH}")


# ===========================================================================
# 2. INSTRUCTION FORMATTING
# ===========================================================================

SYSTEM_PROMPT = (
    "You are an expert in speech synthesis detection. "
    "You will be given a phoneme sequence extracted from a speech utterance using the CUPE-2i phoneme recognizer. "
    "The sequence uses IPA symbols. The token 'noise' represents silence or background frames. "
    "Your task is to classify whether the utterance is genuine human speech or synthesized/spoofed speech. "
    "Respond with exactly one word: either 'bonafide' (genuine) or 'spoof' (synthesized). "
    "Do not explain your reasoning. Output only the label."
)

def format_example(fname: str, record: dict, include_label: bool = True) -> str:
    """
    Format one sample as a chat-style instruction string.

    During training  (include_label=True)  → full conversation including answer.
    During inference (include_label=False) → prompt only, model generates the label.

    The format follows the Llama-3 / Qwen2.5 chat template convention so that
    the tokenizer's apply_chat_template() call will handle special tokens correctly.
    We return a raw dict here; the tokenizer's apply_chat_template is called later.
    """
    phoneme_seq = record["cupe_sequence"].strip()
    label       = record["true_label"]  # "bonafide" or "spoof"

    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": f"Phoneme sequence:\n{phoneme_seq}"},
    ]
    if include_label:
        messages.append({"role": "assistant", "content": label})
    return messages


def build_hf_dataset(data: dict, tokenizer, include_labels: bool = True) -> Dataset:
    """
    Convert {fname: record} dict into a HuggingFace Dataset with a 'text' column
    containing the fully formatted (and tokenized-ready) conversation string.

    SFTTrainer expects a 'text' column of pre-formatted strings by default.
    """
    texts = []
    labels = []
    fnames = []

    for fname, record in data.items():
        messages = format_example(fname, record, include_label=include_labels)
        # apply_chat_template converts the messages list → one string
        # add_generation_prompt=False for training (answer is already in messages)
        # add_generation_prompt=True  for inference (prompt ends before assistant)
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not include_labels,
        )
        texts.append(formatted)
        labels.append(record["true_label"])
        fnames.append(fname)

    return Dataset.from_dict({"text": texts, "label": labels, "fname": fnames})


# ===========================================================================
# 3. MODEL & LORA SETUP
# ===========================================================================

def load_model_and_tokenizer(model_name: str):
    """
    Load the base model in 4-bit (QLoRA) for memory efficiency.
    36 GB VRAM is sufficient for Llama-3 8B in 4-bit with LoRA adapters.
    """
    print(f"[model] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # Most instruction-tuned models need a pad token; eos_token works fine.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"   # important for causal LM training

    # 4-bit NF4 quantization (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[model] Loading model: {model_name} (4-bit QLoRA)")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",              # auto-place on available GPU(s)
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",  # faster on GH200; remove if not installed
    )
    model.config.use_cache = False      # required during training
    model.config.pretraining_tp = 1     # tensor parallelism disabled (single MIG slice)

    return model, tokenizer


def make_lora_config(model_name: str) -> LoraConfig:
    """
    LoRA configuration.

    Target modules: the attention projections + feed-forward projections.
    Both Llama-3 and Qwen2.5 use the same naming convention for these.

    r=16 / alpha=32 is a standard starting point for instruction-following tasks.
    The effective scaling factor is alpha/r = 2.
    """
    # Works for Llama-3 8B and Qwen2.5-7B
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",    # attention
        "gate_proj", "up_proj", "down_proj",        # feed-forward (SwiGLU)
    ]

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=target_modules,
        bias="none",
        inference_mode=False,
    )


# ===========================================================================
# 4. TRAINING
# ===========================================================================

def train(model_name: str, dry_run: bool = False):
    # --- reproducibility ---
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # --- data ---
    # All 100 utterances are used for training.
    # The 10-sample test set is prepared separately by prepare_test_set.py.
    train_data = load_sequences(SEQUENCES_PATH)
    save_train_manifest(train_data)

    # --- model + tokenizer ---
    model, tokenizer = load_model_and_tokenizer(model_name)

    # --- apply LoRA ---
    lora_cfg = make_lora_config(model_name)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    # Expected output: ~1–2% of total parameters are trainable with r=16

    # --- dataset ---
    train_dataset = build_hf_dataset(train_data, tokenizer, include_labels=True)
    print(f"[data] Training samples: {len(train_dataset)}")
    if dry_run:
        print("[dry-run] Sample formatted input:")
        print(train_dataset[0]["text"][:500])
        print("... [truncated]")
        print("[dry-run] Done. Exiting without training.")
        return

    # --- training arguments ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=False,
        bf16=True,                  # GH200 supports bfloat16 natively
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",           # disable wandb/tensorboard by default
        seed=SEED,
        dataloader_num_workers=0,
    )

    # DataCollatorForCompletionOnlyLM masks the prompt tokens in the loss.
    # We only compute cross-entropy loss on the assistant's response ("bonafide"/"spoof"),
    # NOT on the system prompt or user message. This is the key trick for SFT classification.
    #
    # response_template: the token sequence that precedes the answer.
    # For Llama-3 this is the <|start_header_id|>assistant<|end_header_id|> token sequence.
    # For Qwen2.5 this is <|im_start|>assistant.
    if "llama" in model_name.lower():
        response_template = "<|start_header_id|>assistant<|end_header_id|>"
    else:
        response_template = "<|im_start|>assistant"

    data_collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        max_seq_length=MAX_SEQ_LEN,
        dataset_text_field="text",
        peft_config=lora_cfg,
    )

    print("[train] Starting fine-tuning...")
    trainer.train()

    # Save LoRA adapters only (not the full 8B model — they're tiny, ~20MB)
    adapter_path = OUTPUT_DIR / "lora_adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"[train] LoRA adapters saved → {adapter_path}")

    # Save training metadata
    meta = {
        "model_name": model_name,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "num_epochs": NUM_EPOCHS,
        "seed": SEED,
        "train_size": len(train_data),
    }
    with open(OUTPUT_DIR / "training_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("[train] Done.")


# ===========================================================================
# 5. ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"HuggingFace model ID (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Load model and data, print one sample, then exit without training"
    )
    args = parser.parse_args()

    train(model_name=args.model, dry_run=args.dry_run)
