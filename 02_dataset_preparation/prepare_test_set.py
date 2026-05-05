"""
02_dataset_preparation/prepare_test_set.py
------------------------------------------
Selects 10 held-out test utterances for Speaker D_0244 that are NOT already
in the training 100, extracts their CUPE-2i phoneme sequences, and saves:

    02_dataset_preparation/data/test_files.json
        {fname: {true_label, attack, cupe_sequence}}  ← same schema as cupe_sequences_100.json

    02_dataset_preparation/data/train_files.json
        same schema, mirroring cupe_sequences_100.json (the full 100)

Split strategy: stratified, seed=42
    Test  →  5 bonafide + 5 spoof  (from the remaining pool, excluding the 100)
    Train → all 100 already extracted (50 bonafide + 50 spoof)

Usage:
    python 02_dataset_preparation/prepare_test_set.py --audio-dir /path/to/asvspoof5/flac
    python 02_dataset_preparation/prepare_test_set.py --audio-dir /path/to/asvspoof5/flac --dry-run
"""

import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import torch
import torchaudio
from huggingface_hub import hf_hub_download

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT        = Path(__file__).resolve().parent.parent
TSV_PATH         = REPO_ROOT / "02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv"
TARGET_100_PATH  = REPO_ROOT / "02_dataset_preparation/data/target_files_100.txt"
SEQUENCES_100    = REPO_ROOT / "results/phonemes/cupe_sequences_100.json"
TRAIN_SAVE_PATH  = REPO_ROOT / "02_dataset_preparation/data/train_files.json"
TEST_SAVE_PATH   = REPO_ROOT / "02_dataset_preparation/data/test_files.json"

SPEAKER          = "D_0244"
TARGET_SPEAKER   = SPEAKER
TEST_SIZE        = 10       # 5 bonafide + 5 spoof
SEED             = 42


# ===========================================================================
# 1. TSV PARSING
# ===========================================================================

def load_tsv(path: Path) -> list[dict]:
    """
    Parse ASVspoof5 Track 1 TSV.
    Expected columns (tab-separated, no header):
        SPEAKER  FNAME  ENV  CHANNEL  ATTACK  LABEL
    Returns list of dicts.
    """
    records = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            speaker, fname, env, channel, attack, label = parts[:6]
            # Normalise label to match our convention
            norm_label = "bonafide" if label.lower() in ("bonafide", "genuine", "-") else "spoof"
            records.append({
                "speaker": speaker,
                "fname":   fname,
                "attack":  attack,
                "label":   norm_label,
            })
    print(f"[tsv] Loaded {len(records)} total records from {path.name}")
    return records


# ===========================================================================
# 2. CANDIDATE SELECTION
# ===========================================================================

def select_test_utterances(
    tsv_records: list[dict],
    already_used: set[str],
    speaker: str = TARGET_SPEAKER,
    n_test: int = TEST_SIZE,
    seed: int = SEED,
) -> list[dict]:
    """
    From the TSV, filter for the target speaker, exclude the 100 already used,
    then sample n_test/2 bonafide + n_test/2 spoof (stratified, seed=42).
    """
    pool = [r for r in tsv_records if r["speaker"] == speaker and r["fname"] not in already_used]

    bonafide_pool = [r for r in pool if r["label"] == "bonafide"]
    spoof_pool    = [r for r in pool if r["label"] == "spoof"]

    print(f"[select] Pool after excluding 100: {len(bonafide_pool)} bonafide, {len(spoof_pool)} spoof")

    half = n_test // 2
    if len(bonafide_pool) < half or len(spoof_pool) < half:
        raise ValueError(
            f"Not enough utterances in pool: need {half} of each, "
            f"have {len(bonafide_pool)} bonafide and {len(spoof_pool)} spoof."
        )

    rng = random.Random(seed)
    test_bonafide = rng.sample(bonafide_pool, half)
    test_spoof    = rng.sample(spoof_pool,    half)
    selected      = test_bonafide + test_spoof

    print(f"[select] Selected {len(selected)} test utterances "
          f"({half} bonafide + {half} spoof, seed={seed})")
    return selected


# ===========================================================================
# 3. PHONEME EXTRACTION (Tabahi/CUPE-2i)
# ===========================================================================

def load_cupe_model():
    """Download and initialise Tabahi/CUPE-2i — identical to extract_phonemes_cupe.py."""
    print("[model] Downloading Tabahi/CUPE-2i files...")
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
    _import("model_utils", model_utils_path)   # registers itself in sys.modules

    device    = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = model2i.CUPEEmbeddingsExtractor(checkpoint, device=device)
    idx2phone = {v: k for k, v in mapper.phoneme_mapped_index.items()}
    print(f"[model] CUPE-2i loaded on {device} ({len(idx2phone)} phonemes)")
    return extractor, windowing, idx2phone


def extract_phonemes(audio_path: Path, extractor, windowing, idx2phone) -> str:
    """Extract IPA phoneme sequence using Tabahi/CUPE-2i (same pipeline as extract_phonemes_cupe.py)."""
    import soundfile as sf

    waveform, sr = sf.read(str(audio_path))
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)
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


def find_audio_file(fname: str, audio_dir: Path) -> Path | None:
    """Try common extensions: .flac, .wav, .mp3"""
    for ext in (".flac", ".wav", ".mp3"):
        p = audio_dir / (fname + ext)
        if p.exists():
            return p
        # Some releases store files in subdirs by speaker
        p2 = audio_dir / fname[:6] / (fname + ext)
        if p2.exists():
            return p2
    return None


# ===========================================================================
# 4. MAIN
# ===========================================================================

def run(audio_dir: Path, dry_run: bool = False):
    # --- load existing 100 training files ---
    with open(SEQUENCES_100) as f:
        train_sequences = json.load(f)

    already_used = set(train_sequences.keys())
    print(f"[main] Training set: {len(already_used)} utterances (from cupe_sequences_100.json)")

    # --- save train_files.json (mirrors cupe_sequences_100.json exactly) ---
    TRAIN_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAIN_SAVE_PATH, "w") as f:
        json.dump(train_sequences, f, indent=2)
    print(f"[main] Saved train_files.json → {TRAIN_SAVE_PATH}")

    # --- select test utterances from TSV ---
    tsv_records   = load_tsv(TSV_PATH)
    test_selected = select_test_utterances(tsv_records, already_used)

    if dry_run:
        print("[dry-run] Test utterances that would be extracted:")
        for r in test_selected:
            print(f"  {r['fname']}  label={r['label']}  attack={r['attack']}")
        print("[dry-run] Done. No extraction performed.")
        return

    # --- extract CUPE phonemes for test utterances ---
    extractor, windowing, idx2phone = load_cupe_model()

    test_sequences = {}
    for i, record in enumerate(test_selected):
        fname     = record["fname"]
        audio_path = find_audio_file(fname, audio_dir)

        if audio_path is None:
            print(f"[WARN] Audio file not found for {fname} in {audio_dir}. Skipping.")
            continue

        try:
            seq = extract_phonemes(audio_path, extractor, windowing, idx2phone)
            test_sequences[fname] = {
                "true_label":    record["label"],
                "attack":        record["attack"],
                "cupe_sequence": seq,
            }
            print(f"[{i+1:2d}/{len(test_selected)}] {fname} ({record['label']}): "
                  f"{len(seq.split())} tokens")
        except Exception as e:
            print(f"[ERROR] {fname}: {e}")

    # --- save test_files.json ---
    with open(TEST_SAVE_PATH, "w") as f:
        json.dump(test_sequences, f, indent=2)

    n_b = sum(1 for v in test_sequences.values() if v["true_label"] == "bonafide")
    n_s = sum(1 for v in test_sequences.values() if v["true_label"] == "spoof")
    print(f"\n[main] Test set: {len(test_sequences)} utterances ({n_b} bonafide, {n_s} spoof)")
    print(f"[main] Saved test_files.json → {TEST_SAVE_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--audio-dir", type=Path, required=True,
        help="Directory containing ASVspoof5 audio files (.flac)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print which files would be selected, without extracting phonemes"
    )
    args = parser.parse_args()
    run(audio_dir=args.audio_dir, dry_run=args.dry_run)
