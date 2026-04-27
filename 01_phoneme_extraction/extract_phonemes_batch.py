import torch
import soundfile as sf
import pandas as pd
import json
from pathlib import Path
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

# ── Config ────────────────────────────────────────────────────
SAMPLE_RATE = 16000
MODEL_ID    = "facebook/wav2vec2-lv-60-espeak-cv-ft"
AUDIO_DIR   = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/flac_D")
TSV_PATH    = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv")
TARGET_FILE = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/target_files_full.txt")
OUTPUT_PATH = Path("/home/allainb/phoneme-deepfake-detection/results/phonemes/ipa_sequences_full.json")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Load metadata ─────────────────────────────────────────────
df = pd.read_csv(TSV_PATH, sep=" ",
    names=["SPEAKER_ID","FLAC_FILE","GENDER","CODEC","CODEC_Q",
           "CODEC_SEED","ATTACK_TAG","ATTACK_LABEL","KEY","TMP"])

# ── Load model ────────────────────────────────────────────────
print("Loading phoneme model...")
processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
model     = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
model.eval()
print("Model loaded.\n")

# ── Extract phonemes ──────────────────────────────────────────
def extract_ipa(flac_path):
    audio, sr = sf.read(flac_path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected 16kHz, got {sr}Hz")
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    return processor.decode(predicted_ids[0])

# ── Main loop ─────────────────────────────────────────────────
with open(TARGET_FILE) as f:
    target_names = [Path(l.strip()).stem for l in f]

results = {}
for i, fname in enumerate(target_names):
    flac_path = AUDIO_DIR / f"{fname}.flac"
    if not flac_path.exists():
        print(f"[{i+1}/60] SKIP {fname}")
        continue

    row = df[df["FLAC_FILE"] == fname].iloc[0]
    true_label = row["KEY"]
    attack     = row["ATTACK_LABEL"]

    print(f"[{i+1}/60] {fname} | {true_label}", end=" ... ", flush=True)

    try:
        phonemes = extract_ipa(flac_path)
        print(f"OK — {phonemes[:60]}...")
    except Exception as e:
        phonemes = "ERROR"
        print(f"ERROR: {e}")

    results[fname] = {
        "true_label":  true_label,
        "attack":      attack,
        "ipa_sequence": phonemes
    }

# ── Save ──────────────────────────────────────────────────────
with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nSaved: {OUTPUT_PATH}")
print(f"Processed: {len(results)}/60")
