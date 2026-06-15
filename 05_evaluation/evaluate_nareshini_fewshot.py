"""
05_evaluation/evaluate_finetuned.py
------------------------------------
Evaluate the QLoRA fine-tuned model (E_FT) on a test set.

Pipeline:
  1. Load base model + LoRA adapter
  2. For each test file: use cached CTC stream if available, else extract live
  3. Generate one word ("bonafide" / "spoof") with greedy decoding
  4. Compute EER, SMR, FAR, Balanced Accuracy — overall and per-attack
  5. Save per-file predictions + summary

Usage:
    python 05_evaluation/evaluate_finetuned.py
    python 05_evaluation/evaluate_finetuned.py --adapter-dir /tmp/results/finetuned/lora_adapter
    python 05_evaluation/evaluate_finetuned.py --audio-dir /path/to/flac_D
    python 05_evaluation/evaluate_finetuned.py --dry-run   # first 5 files only
    python 05_evaluation/evaluate_finetuned.py \\
        --test-manifest 02_dataset_preparation/data/generalization_test_files.json \\
        --output-dir results/experiments/e_ft_generalization
"""

import argparse
import json
import sys
from typing import Dict, Tuple
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT       = Path(__file__).resolve().parent.parent
TSV_PATH        = REPO_ROOT / "02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv"
TARGET_FILE     = REPO_ROOT / "02_dataset_preparation/data/target_files_100.txt"
CTC_CACHE_PATH  = Path("/tmp/results/e_ft/results.json")
OUT_DIR         = Path("/homes/tamilara/phoneme-deepfake-detection/results/nareshini_ft")

DEFAULT_ADAPTER = "/tmp/results/finetuned/lora_adapter"
DEFAULT_AUDIO   = "/home/allainb/asvspoof5/audio/flac_D"
BASE_MODEL_ID   = "/tmp/hf_cache/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
MAX_CTC_TOKENS  = 800

SYSTEM_PROMPT = (
    "You are a deepfake analyst. You have been given a raw CTC output stream from a speech recognition model Wave2Vec. "
    "A dash represents silence of twenty milliseconds each, more dashes means longer silence. "
    "Alphabetic letters are phonemes, repeated letters mean longer duration. "
    "The pipe symbol represents a word boundary detected by Wave2Vec. "
    "EXAMPLES FROM REAL DATA: "
    "Example bonafide 1: stream ------IN--TEACHING---IN--LLEAADING--MENN---TO---A--NEW--WISDOM shows long irregular silences at unpredictable positions, dramatic phoneme variation, asymmetric boundaries. Label: bonafide. "
    "Example bonafide 2: stream -----TH--AT--OO-V--ERR---AN-D--OOVV--EERR--SS--LL---OWW---LL-Y shows silence lengths varying widely, vowel lengths vary dramatically, organic human pattern. Label: bonafide. "
    "Example spoof 1: stream -----S--A--L-E--T--------------------------------------------------B--IL--K shows extremely long unnatural silence of 50 dashes between words, abrupt boundary transitions revealing A12 concatenation artifacts. Label: spoof. "
    "Example spoof 2: stream F--R-E---F----I-N---|---T---O---R-E--D----A-N-T-L--E--|UNDE-R||ANN-Y shows abrupt boundary transitions with no natural breathing gap, mechanical stitching pattern of unit-selection TTS. Label: spoof. "
    "Now classify the given stream. Pay special attention to boundary transitions and long unnatural silences. "
    "Respond with exactly one word: 'bonafide' (genuine) or 'spoof' (synthesised). "
    "Do not explain your reasoning. Output only the label."
)


# ===========================================================================
# 1. CTC EXTRACTION (live fallback)
# ===========================================================================

_ctc_model  = None
_ctc_labels = None
_ctc_bundle = None

def _load_ctc_model():
    global _ctc_model, _ctc_labels, _ctc_bundle
    if _ctc_model is not None:
        return
    import torchaudio
    print("[ctc] Loading wav2vec2 CTC model (live extraction fallback)...")
    _ctc_bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    _ctc_model  = _ctc_bundle.get_model().eval()
    _ctc_labels = _ctc_bundle.get_labels()
    print("[ctc] Ready.")


def extract_ctc_live(flac_path: Path) -> str:
    import soundfile as sf
    import torchaudio
    _load_ctc_model()
    audio, sr = sf.read(str(flac_path))
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    if sr != _ctc_bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, _ctc_bundle.sample_rate)
    with torch.inference_mode():
        emissions, _ = _ctc_model(waveform)
    tokens = torch.argmax(emissions[0], dim=-1)
    return "".join(_ctc_labels[t] for t in tokens)[:MAX_CTC_TOKENS]


# ===========================================================================
# 2. MODEL LOADING
# ===========================================================================

def load_model_and_tokenizer(adapter_dir: str):
    print(f"[model] Loading tokenizer from adapter: {adapter_dir}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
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

    print(f"[model] Loading base model {BASE_MODEL_ID} in 4-bit QLoRA...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    base.config.use_cache = False

    print(f"[model] Merging LoRA adapter from {adapter_dir}...")
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    print("[model] Ready.\n")
    return model, tokenizer


# ===========================================================================
# 3. INFERENCE
# ===========================================================================

def predict(model, tokenizer, ctc_stream: str) -> Tuple[str, float, str]:
    """
    Run one inference step. Returns (prediction, confidence).

    Strategy: generate up to 5 tokens with greedy decoding, decode,
    take the first word. The fine-tuned model should output a single word.
    Confidence is derived from the softmax probability of the chosen label's
    first token vs. the other label's first token.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f'CTC TOKEN STREAM: "{ctc_stream}"'},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
        return_tensors="pt", return_dict=True
    ).to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    raw     = tokenizer.decode(new_ids, skip_special_tokens=True).strip().lower()
    first_word = raw.split()[0] if raw.split() else ""

    if first_word == "bonafide":
        pred = "bonafide"
    elif first_word == "spoof":
        pred = "spoof"
    else:
        pred = "PARSE_ERROR"

    # Compute a simple confidence: logit gap between "bonafide" and "spoof" tokens
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1, :]  # logits at last prompt position

    id_b = tokenizer.encode("bonafide", add_special_tokens=False)[0]
    id_s = tokenizer.encode("spoof",    add_special_tokens=False)[0]
    probs = torch.softmax(logits[[id_b, id_s]], dim=0)
    conf  = float(probs[0] if pred == "bonafide" else probs[1]) if pred != "PARSE_ERROR" else 0.5

    return pred, conf, raw


# ===========================================================================
# 4. METRICS
# ===========================================================================

def compute_metrics(results: dict) -> dict:
    tp = fp = tn = fn = 0
    for entry in results.values():
        true = entry["true_label"]
        pred = entry["prediction"]
        if   true == "spoof"    and pred == "spoof":    tp += 1
        elif true == "spoof"    and pred == "bonafide": fn += 1
        elif true == "bonafide" and pred == "spoof":    fp += 1
        elif true == "bonafide" and pred == "bonafide": tn += 1
    total_spoof    = tp + fn
    total_bonafide = fp + tn
    smr     = fn / total_spoof    if total_spoof    > 0 else 0.0
    far     = fp / total_bonafide if total_bonafide > 0 else 0.0
    bal_acc = 1 - (smr + far) / 2
    eer     = (smr + far) / 2
    return {"eer": eer, "bal_acc": bal_acc, "smr": smr, "far": far,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


# ===========================================================================
# 5. MAIN
# ===========================================================================

def load_manifest(manifest_path: str) -> Dict[str, dict]:
    """
    Load a JSON manifest: [{"filename": "...", "label": "...", "attack": "..."}, ...]
    Returns {filename: {"true_label": ..., "attack": ...}}.
    """
    entries = json.load(open(manifest_path))
    return {e["filename"]: {"true_label": e["label"], "attack": e["attack"]}
            for e in entries}


def load_default_targets() -> Dict[str, dict]:
    """
    Build the same {filename: {true_label, attack}} dict from target_files_100.txt + TSV.
    """
    df = pd.read_csv(TSV_PATH, sep=" ",
        names=["SPEAKER_ID","FLAC_FILE","GENDER","CODEC","CODEC_Q",
               "CODEC_SEED","ATTACK_TAG","ATTACK_LABEL","KEY","TMP"])
    with open(TARGET_FILE) as f:
        fnames = [Path(l.strip()).stem for l in f if l.strip()]
    out = {}
    for fname in fnames:
        rows = df[df["FLAC_FILE"] == fname]
        if rows.empty:
            continue
        row = rows.iloc[0]
        out[fname] = {"true_label": row.KEY, "attack": row.ATTACK_LABEL}
    return out


def print_metrics_block(label: str, metrics: dict, n_total: int, n_errors: int):
    print(f"  {label}")
    print(f"  {'─'*40}")
    print(f"  EER              : {metrics['eer']:.3f}")
    print(f"  Balanced Acc     : {metrics['bal_acc']:.3f}")
    print(f"  SMR (spoof miss) : {metrics['smr']:.3f}")
    print(f"  FAR (false alarm): {metrics['far']:.3f}")
    print(f"  TP={metrics['tp']}  FN={metrics['fn']}  "
          f"FP={metrics['fp']}  TN={metrics['tn']}")
    if n_errors:
        print(f"  Parse errors     : {n_errors} / {n_total}")


def run(adapter_dir: str, audio_dir: str, dry_run: bool,
        test_manifest: str, out_dir: str):

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / "results.json"

    # --- load test manifest ---
    if test_manifest:
        target_meta = load_manifest(test_manifest)
        print(f"[data] Manifest: {test_manifest} — {len(target_meta)} files")
    else:
        target_meta = load_default_targets()
        print(f"[data] Default test set: {len(target_meta)} files")

    targets = list(target_meta.keys())
    if dry_run:
        targets = targets[:5]
        print(f"[dry-run] Evaluating on first {len(targets)} files only.\n")

    # --- load CTC cache ---
    ctc_cache: Dict[str, str] = {}
    if CTC_CACHE_PATH.exists():
        raw_cache = json.load(open(CTC_CACHE_PATH))
        ctc_cache = {k: v["ctc_stream"] for k, v in raw_cache.items()}
        print(f"[ctc] Loaded {len(ctc_cache)} cached CTC streams.")

    # --- resume ---
    if out_file.exists():
        results = json.load(open(out_file))
        print(f"[resume] {len(results)}/{len(targets)} already done.")
    else:
        results = {}

    remaining = [t for t in targets if t not in results]
    if not remaining:
        print("All files already evaluated.")
    else:
        model, tokenizer = load_model_and_tokenizer(adapter_dir)
        audio_path = Path(audio_dir)

        for i, fname in enumerate(remaining):
            meta = target_meta.get(fname)
            if meta is None:
                print(f"  [{i+1}/{len(remaining)}] {fname} — not in manifest, skipping")
                continue

            if fname in ctc_cache:
                stream   = ctc_cache[fname]
                src_flag = "cached"
            else:
                flac_path = audio_path / f"{fname}.flac"
                if not flac_path.exists():
                    print(f"  [{i+1}/{len(remaining)}] MISSING audio: {fname}")
                    continue
                stream   = extract_ctc_live(flac_path)
                src_flag = "live"

            print(f"  [{i+1}/{len(remaining)}] {fname} | {meta['true_label']} "
                  f"[{meta['attack']}] [{src_flag}]", end=" ... ", flush=True)

            try:
                pred, conf, raw_output = predict(model, tokenizer, stream)
                print(f"-> {pred} (conf={conf:.2f})")
            except Exception as e:
                pred, conf, raw_output = "PARSE_ERROR", 0.5, str(e)
                print(f"-> ERROR: {e}")

            results[fname] = {
                "true_label": meta["true_label"],
                "attack":     meta["attack"],
                "prediction": pred,
                "confidence": conf,
                "raw_output": raw_output,
                "ctc_source": src_flag,
                "ctc_stream": stream,
            }
            json.dump(results, open(out_file, "w"), indent=2)

    # --- overall metrics ---
    valid    = {k: v for k, v in results.items()
                if v["prediction"] in ("bonafide", "spoof")}
    n_errors = len(results) - len(valid)
    overall  = compute_metrics(valid)

    # --- per-attack metrics ---
    attacks = sorted({v["attack"] for v in valid.values()})
    per_attack = {}
    for atk in attacks:
        subset = {k: v for k, v in valid.items() if v["attack"] == atk}
        per_attack[atk] = compute_metrics(subset)

    summary = {
        "experiment":  "E_FT",
        "adapter_dir": adapter_dir,
        "base_model":  BASE_MODEL_ID,
        "manifest":    test_manifest or str(TARGET_FILE),
        "n_total":     len(targets),
        "n_evaluated": len(results),
        "n_errors":    n_errors,
        "overall":     overall,
        "per_attack":  per_attack,
    }
    json.dump(summary, open(out_path / "summary.json", "w"), indent=2)

    # --- print ---
    print(f"\n{'='*46}")
    print(f"  E_FT — Fine-tuned Llama-3.1-8B (CTC)")
    print(f"  Files: {len(results)} / {len(targets)}")
    print(f"{'='*46}")
    print_metrics_block("OVERALL", overall, len(results), n_errors)

    if per_attack:
        print(f"\n  {'─'*40}")
        print(f"  {'Attack':<10} {'EER':>6} {'BalAcc':>8} {'SMR':>6} {'FAR':>6}")
        print(f"  {'─'*40}")
        for atk, m in per_attack.items():
            print(f"  {atk:<10} {m['eer']:>6.3f} {m['bal_acc']:>8.3f} "
                  f"{m['smr']:>6.3f} {m['far']:>6.3f}")
        print(f"  {'─'*40}")

    print(f"{'='*46}")
    print(f"  Results → {out_file}")
    print(f"  Summary → {out_path / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir",   default=DEFAULT_ADAPTER,
                        help=f"LoRA adapter directory (default: {DEFAULT_ADAPTER})")
    parser.add_argument("--audio-dir",     default=DEFAULT_AUDIO,
                        help=f"Directory containing .flac files (default: {DEFAULT_AUDIO})")
    parser.add_argument("--test-manifest", default=None,
                        help="JSON manifest: [{filename, label, attack}, ...]. "
                             "If omitted, uses target_files_100.txt + TSV.")
    parser.add_argument("--output-dir",    default=str(OUT_DIR),
                        help=f"Directory for results.json and summary.json "
                             f"(default: {OUT_DIR})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run on first 5 files only")
    args = parser.parse_args()

    run(adapter_dir=args.adapter_dir, audio_dir=args.audio_dir,
        dry_run=args.dry_run, test_manifest=args.test_manifest,
        out_dir=args.output_dir)
