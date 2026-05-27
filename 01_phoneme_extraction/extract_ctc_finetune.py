"""
Extract CTC token streams (WAV2VEC2_ASR_BASE_960H) for the fine-tuning set.
Input:  02_dataset_preparation/data/finetune_train_files.json
Output: results/phonemes/ctc_sequences_finetune.json
        {"D_0000012345": {"ctc_stream": "...", "label": "bonafide"}, ...}
Resumable: files already in the output JSON are skipped.
"""
import json
import sys
import torch
import torchaudio
import soundfile as sf
from pathlib import Path
from tqdm import tqdm

REPO_ROOT   = Path(__file__).resolve().parent.parent
AUDIO_DIR   = Path("/home/allainb/asvspoof5/audio/flac_D")
INPUT_PATH  = REPO_ROOT / "02_dataset_preparation/data/finetune_train_files.json"
OUTPUT_PATH = REPO_ROOT / "results/phonemes/ctc_sequences_finetune.json"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

MAX_TOKENS = 800

# ── Load input list ───────────────────────────────────────────────────────────
with open(INPUT_PATH) as f:
    finetune_list = json.load(f)
label_map = {entry["filename"]: entry["label"] for entry in finetune_list}

# ── Resume: load existing output ──────────────────────────────────────────────
if OUTPUT_PATH.exists():
    with open(OUTPUT_PATH) as f:
        results = json.load(f)
    print(f"Resuming — {len(results)}/{len(finetune_list)} already done.")
else:
    results = {}

remaining = [e for e in finetune_list if e["filename"] not in results]
if not remaining:
    print("All files already extracted.")
    sys.exit(0)

# ── Load CTC model ────────────────────────────────────────────────────────────
print("Loading wav2vec2 CTC model...")
bundle    = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
ctc_model = bundle.get_model()
labels    = bundle.get_labels()
ctc_model.eval()
print("Ready.\n")

def extract_ctc(flac_path: Path) -> str:
    audio, sr = sf.read(str(flac_path))
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    if sr != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)
    with torch.inference_mode():
        emissions, _ = ctc_model(waveform)
    tokens = torch.argmax(emissions[0], dim=-1)
    return "".join(labels[t] for t in tokens)[:MAX_TOKENS]

# ── Main loop ─────────────────────────────────────────────────────────────────
n_ok  = 0
n_err = 0

for entry in tqdm(remaining, desc="Extracting CTC", unit="file"):
    fname     = entry["filename"]
    label     = entry["label"]
    flac_path = AUDIO_DIR / f"{fname}.flac"

    if not flac_path.exists():
        tqdm.write(f"MISSING: {fname}")
        n_err += 1
        continue

    try:
        stream = extract_ctc(flac_path)
    except Exception as e:
        tqdm.write(f"ERROR {fname}: {e}")
        n_err += 1
        continue

    results[fname] = {"ctc_stream": stream, "label": label}
    n_ok += 1

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

# ── Summary ───────────────────────────────────────────────────────────────────
n_bonafide = sum(1 for v in results.values() if v["label"] == "bonafide")
n_spoof    = sum(1 for v in results.values() if v["label"] == "spoof")

print(f"\nDone.")
print(f"  Saved         : {OUTPUT_PATH}")
print(f"  Total in file : {len(results)}")
print(f"  Bonafide      : {n_bonafide}")
print(f"  Spoof         : {n_spoof}")
if n_err:
    print(f"  Errors/missing: {n_err}")
