"""
04_finetuning/finetune_lora.py
------------------------------
QLoRA fine-tuning of Llama-3.1-8B-Instruct on CTC token streams
for binary bonafide/spoof classification.

Approach: generative SFT — the model generates exactly one word ("bonafide"
or "spoof"). Loss is computed only on the assistant response token(s),
not on the system prompt or user message.

Input:  results/phonemes/ctc_sequences_finetune.json
        {"D_XXXXXXXXX": {"ctc_stream": "...", "label": "bonafide"|"spoof"}}

Output: results/finetuned/lora_adapter/   (LoRA weights + tokenizer)
        results/finetuned/training_meta.json

Environment: EURECOM JupyterHub, GH200 MIG 2g.36gb (36 GB VRAM).

Usage:
    python 04_finetuning/finetune_lora.py \
        --input results/phonemes/ctc_sequences_finetune.json \
        --output-dir results/finetuned
    python 04_finetuning/finetune_lora.py --input ... --output-dir ... --dry-run
    python 04_finetuning/finetune_lora.py --input ... --output-dir ... --epochs 3 --lr 1e-4
"""

import argparse
import os
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT      = Path(__file__).resolve().parent.parent
SEQUENCES_PATH = REPO_ROOT / "results/phonemes/ctc_sequences_finetune.json"
OUTPUT_DIR     = REPO_ROOT / "results/finetuned"

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
MODEL_ID      = "meta-llama/Llama-3.1-8B-Instruct"
SEED          = 42
MAX_SEQ_LEN   = 1024  # CTC streams up to ~800 chars + system prompt + label overhead
NUM_EPOCHS    = 5
BATCH_SIZE    = 1       # per-device; effective batch = BATCH_SIZE * GRAD_ACCUM
GRAD_ACCUM    = 16
LEARNING_RATE = 2e-4
LORA_R        = 16
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.05
LORA_TARGETS  = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]

SYSTEM_PROMPT = (
    "You are a forensic speech analyst specialising in voice deepfake detection. "
    "You will be given a raw CTC token stream produced by a wav2vec2 acoustic model. "
    "In this stream '|' represents word boundaries; '-' represents the CTC blank token, "
    "which may indicate silence, pause, or inter-phoneme uncertainty; repeated characters "
    "indicate phoneme duration (e.g. 'SSS' is a longer /s/ than 'S'). "
    "Analyse the silence structure, phoneme cluster lengths, and timing variability "
    "to decide whether the utterance is genuine human speech or synthesised audio. "
    "Respond with exactly one word: 'bonafide' (genuine) or 'spoof' (synthesised). "
    "Do not explain your reasoning. Output only the label."
)

# The token sequence that immediately precedes the assistant's one-word answer.
# DataCollatorForCompletionOnlyLM uses this to mask prompt tokens from the loss.
RESPONSE_TEMPLATE = "<|start_header_id|>assistant<|end_header_id|>"


# ===========================================================================
# 1. DATA
# ===========================================================================

def load_sequences(path: Path) -> dict:
    with open(path) as f:
        data = json.load(f)
    n_bonafide = sum(1 for v in data.values() if v["label"] == "bonafide")
    n_spoof    = sum(1 for v in data.values() if v["label"] == "spoof")
    print(f"[data] {len(data)} sequences — {n_bonafide} bonafide, {n_spoof} spoof")
    return data


def build_hf_dataset(data: dict, tokenizer) -> Dataset:
    texts = []
    for fname, record in data.items():
        messages = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": f'CTC TOKEN STREAM: "{record["ctc_stream"]}"'},
            {"role": "assistant", "content": record["label"]},
        ]
        texts.append(tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        ))
    return Dataset.from_dict({"text": texts})


# ===========================================================================
# 2. MODEL
# ===========================================================================

def load_model_and_tokenizer(model_id: str):
    print(f"[model] Loading tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[model] Loading {model_id} in 4-bit QLoRA...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.config.use_cache      = False
    model.config.pretraining_tp = 1
    return model, tokenizer


def make_lora_config() -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
        inference_mode=False,
    )


# ===========================================================================
# 3. TRAINING
# ===========================================================================

def train(sequences_path: Path, output_dir: Path,
          dry_run: bool = False, num_epochs: int = NUM_EPOCHS,
          lr: float = LEARNING_RATE):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    data = load_sequences(sequences_path)
    model, tokenizer = load_model_and_tokenizer(MODEL_ID)

    lora_cfg = make_lora_config()
    model    = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = build_hf_dataset(data, tokenizer)
    print(f"[data] Training samples: {len(dataset)}")

    if dry_run:
        print("\n[dry-run] Sample formatted input (first 600 chars):")
        print(dataset[0]["text"][:600])
        print("...\n[dry-run] Exiting without training.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        fp16=False,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        seed=SEED,
        dataloader_num_workers=0,
    )

    data_collator = DataCollatorForCompletionOnlyLM(
        response_template=RESPONSE_TEMPLATE,
        tokenizer=tokenizer,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        max_seq_length=MAX_SEQ_LEN,
        dataset_text_field="text",
        peft_config=lora_cfg,
    )

    print("[train] Starting fine-tuning...")
    trainer.train()

    adapter_path = output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    print(f"[train] LoRA adapters saved → {adapter_path}")

    meta = {
        "model_id":    MODEL_ID,
        "input_file":  str(sequences_path),
        "lora_r":      LORA_R,
        "lora_alpha":  LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "lora_targets": LORA_TARGETS,
        "num_epochs":  num_epochs,
        "batch_size":  BATCH_SIZE,
        "grad_accum":  GRAD_ACCUM,
        "lr":          lr,
        "seed":        SEED,
        "train_size":  len(data),
    }
    with open(output_dir / "training_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("[train] Done.")


# ===========================================================================
# 4. ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path,
                        help="Path to CTC sequences JSON (output of extract_ctc_finetune.py)")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Directory to write lora_adapter/ and training_meta.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="Load model and data, print one sample, exit without training")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--lr",     type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    train(
        sequences_path=args.input,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        num_epochs=args.epochs,
        lr=args.lr,
    )
