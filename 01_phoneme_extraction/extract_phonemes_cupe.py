import json, torch, torchaudio, importlib.util, soundfile as sf
from pathlib import Path
from huggingface_hub import hf_hub_download
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
AUDIO_DIR   = Path("/home/allainb/asvspoof5/audio/flac_D")
TSV_PATH    = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv")
TARGET_FILE = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/target_files_100.txt")
OUTPUT      = Path("/home/allainb/phoneme-deepfake-detection/results/phonemes/cupe_sequences_100.json")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# ── Load metadata ─────────────────────────────────────────────────────────────
df = pd.read_csv(TSV_PATH, sep=" ",
    names=["SPEAKER_ID","FLAC_FILE","GENDER","CODEC","CODEC_Q",
           "CODEC_SEED","ATTACK_TAG","ATTACK_LABEL","KEY","TMP"])

with open(TARGET_FILE) as f:
    targets = [Path(l.strip()).stem for l in f]

# ── Download and load CUPE-2i ─────────────────────────────────────────────────
print("Downloading CUPE-2i files...")
repo_id = "Tabahi/CUPE-2i"

import sys

# Download all files first so they land in the same cache snapshot dir
model_utils_path = hf_hub_download(repo_id, "model_utils.py")
model2i_path     = hf_hub_download(repo_id, "model2i.py")
windowing_path   = hf_hub_download(repo_id, "windowing.py")
mapper_path      = hf_hub_download(repo_id, "mapper.py")
checkpoint       = hf_hub_download(repo_id,
    "ckpt/en_libri1000_uj01d_e199_val_GER=0.2307.ckpt")

# Add snapshot dir to sys.path so inter-module imports resolve
import sys
snapshot_dir = str(Path(model2i_path).parent)
if snapshot_dir not in sys.path:
    sys.path.insert(0, snapshot_dir)

def import_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

model_utils = import_module("model_utils", model_utils_path)
model2i     = import_module("model2i",     model2i_path)
windowing   = import_module("windowing",   windowing_path)
mapper      = import_module("mapper",      mapper_path)

device    = "cuda" if torch.cuda.is_available() else "cpu"
extractor = model2i.CUPEEmbeddingsExtractor(checkpoint, device=device)
print(f"CUPE loaded on {device}\n")

# ── Phoneme index → IPA symbol ────────────────────────────────────────────────
# mapper.py exposes PHONEME_LIST or similar — adapt if needed
# phoneme_mapped_index is {symbol: index} — invert to get {index: symbol}
idx2phone = {v: k for k, v in mapper.phoneme_mapped_index.items()}
print(f"Phoneme map loaded: {len(idx2phone)} symbols")

def extract_cupe(flac_path):
    """Return a string of space-separated IPA symbols for one audio file."""
    audio, sr = sf.read(str(flac_path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)

    audio_batch   = waveform.unsqueeze(0)
    windowed      = windowing.slice_windows(audio_batch, 16000, 120, 80)
    b, n, w       = windowed.shape
    windows_flat  = windowed.reshape(-1, w)

    with torch.no_grad():
        logits_ph, _ = extractor.predict(windows_flat,
                                         return_embeddings=False,
                                         groups_only=False)

    # argmax over phoneme classes per frame
    preds = torch.argmax(logits_ph, dim=-1).cpu().numpy().flatten()

    # collapse consecutive duplicates (CTC-style decoding)
    symbols = []
    prev = None
    for idx in preds:
        if idx != prev:
            sym = idx2phone.get(int(idx), str(idx))
            symbols.append(sym)
            prev = idx

    return " ".join(symbols)

# ── Resume from checkpoint ────────────────────────────────────────────────────
results = json.load(open(OUTPUT)) if OUTPUT.exists() else {}
print(f"Resuming — {len(results)}/{len(targets)} already done\n")

for i, fname in enumerate(targets):
    if fname in results:
        print(f"[{i+1}/{len(targets)}] SKIP {fname}")
        continue

    flac_path = AUDIO_DIR / f"{fname}.flac"
    if not flac_path.exists():
        print(f"[{i+1}/{len(targets)}] MISSING {fname}")
        continue

    row        = df[df["FLAC_FILE"] == fname].iloc[0]
    true_label = row["KEY"]
    attack     = row["ATTACK_LABEL"]

    print(f"[{i+1}/{len(targets)}] {fname} | {true_label}", end=" ... ", flush=True)
    try:
        seq = extract_cupe(flac_path)
        print(f"OK ({len(seq.split())} phones)")
    except Exception as e:
        seq = ""
        print(f"ERROR: {e}")

    results[fname] = {
        "true_label":    true_label,
        "attack":        attack,
        "cupe_sequence": seq
    }

    # Save after every file
    with open(OUTPUT, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nDone: {len(results)}/{len(targets)}")
