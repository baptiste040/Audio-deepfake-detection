import importlib.util
import json
import sys
import torch
import torchaudio
import soundfile as sf
import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download

# ── Config ────────────────────────────────────────────────────
AUDIO_DIR   = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/flac_D")
TSV_PATH    = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv")
TARGET_FILE = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/target_files_full.txt")
OUTPUT_PATH = Path("/home/allainb/phoneme-deepfake-detection/results/phonemes/ipa_sequences_full.json")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Load metadata ─────────────────────────────────────────────
df = pd.read_csv(TSV_PATH, sep=" ",
    names=["SPEAKER_ID","FLAC_FILE","GENDER","CODEC","CODEC_Q",
           "CODEC_SEED","ATTACK_TAG","ATTACK_LABEL","KEY","TMP"])

# ── Load Tabahi/CUPE-2i ───────────────────────────────────────
print("Downloading CUPE-2i files...")
repo_id          = "Tabahi/CUPE-2i"
model_utils_path = hf_hub_download(repo_id, "model_utils.py")
model2i_path     = hf_hub_download(repo_id, "model2i.py")
windowing_path   = hf_hub_download(repo_id, "windowing.py")
mapper_path      = hf_hub_download(repo_id, "mapper.py")
checkpoint       = hf_hub_download(repo_id,
    "ckpt/en_libri1000_uj01d_e199_val_GER=0.2307.ckpt")

snapshot_dir = str(Path(model2i_path).parent)
if snapshot_dir not in sys.path:
    sys.path.insert(0, snapshot_dir)

def _import(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

model2i   = _import("model2i",   model2i_path)
windowing = _import("windowing", windowing_path)
mapper    = _import("mapper",    mapper_path)
_import("model_utils", model_utils_path)

device    = "cuda" if torch.cuda.is_available() else "cpu"
extractor = model2i.CUPEEmbeddingsExtractor(checkpoint, device=device)
idx2phone = {v: k for k, v in mapper.phoneme_mapped_index.items()}
print(f"CUPE-2i loaded on {device}.\n")

# ── Extract phonemes ──────────────────────────────────────────
def extract_ipa(flac_path):
    audio, sr = sf.read(str(flac_path))
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)

    audio_batch  = waveform.unsqueeze(0)
    windowed     = windowing.slice_windows(audio_batch, 16000, 120, 80)
    b, n, w      = windowed.shape
    windows_flat = windowed.reshape(-1, w)

    with torch.no_grad():
        logits_ph, _ = extractor.predict(windows_flat, return_embeddings=False, groups_only=False)

    preds = torch.argmax(logits_ph, dim=-1).cpu().numpy().flatten()
    symbols, prev = [], None
    for idx in preds:
        if idx != prev:
            symbols.append(idx2phone.get(int(idx), str(idx)))
            prev = idx
    return " ".join(symbols)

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
