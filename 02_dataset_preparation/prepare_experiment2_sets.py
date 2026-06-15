"""
Build experiment-2 train and test manifests for multi-attack generalisation.

Outputs (all in 02_dataset_preparation/data/):

  exp2_train_files.json
      For each attack A01–A08: 500 spoof from the TRAIN protocol,
      codec-balanced across AC1/AC2/AC3 (≈167/167/166 each).
      Plus 500 bonafide from the TRAIN protocol.
      Flat list of {"filename": stem, "label": "spoof"|"bonafide"}.
      Total: 4 500.

  exp2_test_files.json
      For each attack A09–A16: 500 spoof from the DEV protocol.
      Plus 500 A01 spoof from the TRAIN protocol NOT already in
      exp2_train_files.json.
      Plus 500 bonafide from the DEV protocol.
      Flat list of {"filename": stem, "label": ..., "attack": ...}.
      "attack" is set on every entry (bonafide entries → "bonafide").
      Total: 5 000.

  exp2_audio_targets_train.txt
      Every unique stem from the TRAIN partition:
        A01–A08 training spoof + 500 train bonafide + 500 held-out A01 test spoof.

  exp2_audio_targets_dev.txt
      Every unique stem from the DEV partition:
        A09–A16 test spoof + 500 dev bonafide.

Usage:
    python 02_dataset_preparation/prepare_experiment2_sets.py [--seed 42]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR  = REPO_ROOT / "02_dataset_preparation/data"
TRAIN_TSV = DATA_DIR / "ASVspoof5.train.tsv"
DEV_TSV   = DATA_DIR / "ASVspoof5.dev.track_1.tsv"

TRAIN_ATTACKS = [f"A{i:02d}" for i in range(1, 9)]   # A01–A08
TEST_ATTACKS  = [f"A{i:02d}" for i in range(9, 17)]  # A09–A16
CODECS        = ["AC1", "AC2", "AC3"]
N_PER_ATTACK  = 500
N_BONAFIDE    = 500

TSV_COLS = ["SPEAKER_ID", "FLAC_FILE", "GENDER", "CODEC", "CODEC_Q",
            "CODEC_SEED", "ATTACK_TAG", "ATTACK_LABEL", "KEY", "TMP"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"[error] TSV not found: {path}")
    df = pd.read_csv(path, sep=" ", names=TSV_COLS)
    print(f"[tsv] {path.name}: {len(df):,} rows "
          f"(bonafide={( df['KEY']=='bonafide').sum():,}, "
          f"spoof={(df['KEY']=='spoof').sum():,})")
    return df


def sample_codec_balanced(df: pd.DataFrame, attack: str, n: int, seed: int,
                           exclude: Optional[Set[str]] = None) -> pd.DataFrame:
    """
    Sample n rows for `attack`, balanced across CODECS.
    Rows whose FLAC_FILE is in `exclude` are removed from the pool first.
    If a codec pool is smaller than the per-codec quota, the shortfall is
    distributed to whichever codec still has remaining capacity.
    """
    pool = df[df["ATTACK_LABEL"] == attack].copy()
    if exclude:
        pool = pool[~pool["FLAC_FILE"].isin(exclude)]

    per_codec = n // len(CODECS)   # base quota per codec
    frames: List[pd.DataFrame] = []
    remainder = n

    # --- first pass: take up to per_codec from each codec ---
    for codec in CODECS:
        sub = pool[pool["ATTACK_TAG"] == codec]
        k = min(per_codec, len(sub))
        if k > 0:
            frames.append(sub.sample(n=k, random_state=seed))
        remainder -= k

    # --- fill any leftover slots from codecs with unused capacity ---
    if remainder > 0:
        already_taken = (
            pd.concat(frames)["FLAC_FILE"].tolist() if frames else []
        )
        taken_set = set(already_taken)
        for codec in CODECS:
            if remainder == 0:
                break
            sub = pool[pool["ATTACK_TAG"] == codec]
            extra = sub[~sub["FLAC_FILE"].isin(taken_set)]
            k = min(remainder, len(extra))
            if k > 0:
                frames.append(extra.sample(n=k, random_state=seed))
                taken_set.update(extra.head(k)["FLAC_FILE"].tolist())
                remainder -= k

    result = pd.concat(frames).drop_duplicates(subset="FLAC_FILE")

    if len(result) < n:
        print(f"  [warn] {attack}: requested {n}, got {len(result)} "
              f"(pool exhausted after exclusions)")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(seed: int) -> None:
    random.seed(seed)

    df_train = read_tsv(TRAIN_TSV)
    df_dev   = read_tsv(DEV_TSV)

    # ── TRAIN MANIFEST ────────────────────────────────────────────────────────
    train_records: List[Dict] = []
    train_stems_by_attack: Dict[str, Set[str]] = {}
    train_counts: Dict[str, int] = {}

    for attack in TRAIN_ATTACKS:
        sampled = sample_codec_balanced(df_train, attack, N_PER_ATTACK, seed)
        stems = set(sampled["FLAC_FILE"].tolist())
        train_stems_by_attack[attack] = stems
        train_counts[attack] = len(stems)
        for stem in stems:
            train_records.append({"filename": stem, "label": "spoof"})

    bonafide_train = df_train[df_train["KEY"] == "bonafide"].sample(
        n=N_BONAFIDE, random_state=seed
    )
    bonafide_train_stems = set(bonafide_train["FLAC_FILE"].tolist())
    for stem in bonafide_train_stems:
        train_records.append({"filename": stem, "label": "bonafide"})

    random.shuffle(train_records)

    # ── TEST MANIFEST ─────────────────────────────────────────────────────────
    test_records: List[Dict] = []
    test_stems_by_attack: Dict[str, Set[str]] = {}
    test_counts: Dict[str, int] = {}

    # A09–A16 from dev (simple random sample — no codec constraint for test)
    for attack in TEST_ATTACKS:
        pool = df_dev[df_dev["ATTACK_LABEL"] == attack]
        k = min(N_PER_ATTACK, len(pool))
        sampled = pool.sample(n=k, random_state=seed)
        stems = set(sampled["FLAC_FILE"].tolist())
        test_stems_by_attack[attack] = stems
        test_counts[attack] = len(stems)
        for stem in stems:
            test_records.append({"filename": stem, "label": "spoof", "attack": attack})

    # 500 A01 from train, excluding stems already used in training
    a01_exclude = train_stems_by_attack.get("A01", set())
    a01_test = sample_codec_balanced(
        df_train, "A01", N_PER_ATTACK, seed, exclude=a01_exclude
    )
    a01_test_stems = set(a01_test["FLAC_FILE"].tolist())
    test_stems_by_attack["A01"] = a01_test_stems
    test_counts["A01"] = len(a01_test_stems)
    for stem in a01_test_stems:
        test_records.append({"filename": stem, "label": "spoof", "attack": "A01"})

    # 500 bonafide from dev
    bonafide_dev_pool = df_dev[df_dev["KEY"] == "bonafide"]
    bonafide_dev = bonafide_dev_pool.sample(
        n=min(N_BONAFIDE, len(bonafide_dev_pool)), random_state=seed
    )
    bonafide_dev_stems = set(bonafide_dev["FLAC_FILE"].tolist())
    test_counts["bonafide"] = len(bonafide_dev_stems)
    for stem in bonafide_dev_stems:
        test_records.append({"filename": stem, "label": "bonafide", "attack": "bonafide"})

    random.shuffle(test_records)

    # ── AUDIO TARGET LISTS ────────────────────────────────────────────────────
    # Train partition: A01–A08 training spoof + train bonafide + A01 test spoof
    train_audio: Set[str] = set()
    for attack in TRAIN_ATTACKS:
        train_audio |= train_stems_by_attack[attack]
    train_audio |= bonafide_train_stems
    train_audio |= a01_test_stems   # held-out A01 test spoof come from train files

    # Dev partition: A09–A16 test spoof + dev bonafide
    dev_audio: Set[str] = set()
    for attack in TEST_ATTACKS:
        dev_audio |= test_stems_by_attack[attack]
    dev_audio |= bonafide_dev_stems

    # ── SAVE ──────────────────────────────────────────────────────────────────
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_out       = DATA_DIR / "exp2_train_files.json"
    test_out        = DATA_DIR / "exp2_test_files.json"
    train_audio_out = DATA_DIR / "exp2_audio_targets_train.txt"
    dev_audio_out   = DATA_DIR / "exp2_audio_targets_dev.txt"

    with open(train_out, "w") as f:
        json.dump(train_records, f, indent=2)

    with open(test_out, "w") as f:
        json.dump(test_records, f, indent=2)

    with open(train_audio_out, "w") as f:
        for stem in sorted(train_audio):
            f.write(stem + "\n")

    with open(dev_audio_out, "w") as f:
        for stem in sorted(dev_audio):
            f.write(stem + "\n")

    # ── SUMMARY ───────────────────────────────────────────────────────────────
    print()
    print("── exp2_train_files.json ────────────────────────────────────────")
    print(f"  Total entries : {len(train_records)}")
    for attack in TRAIN_ATTACKS:
        print(f"  {attack} spoof    : {train_counts[attack]}")
    print(f"  bonafide      : {len(bonafide_train_stems)}")

    print()
    print("── exp2_test_files.json ─────────────────────────────────────────")
    print(f"  Total entries : {len(test_records)}")
    for attack in TEST_ATTACKS:
        print(f"  {attack} spoof    : {test_counts[attack]}")
    print(f"  A01 spoof     : {test_counts['A01']}  (held-out from train partition)")
    print(f"  bonafide      : {test_counts['bonafide']}")

    # Verify no A01 overlap between train and test
    a01_overlap = train_stems_by_attack.get("A01", set()) & a01_test_stems
    print()
    print("── Integrity checks ─────────────────────────────────────────────")
    print(f"  A01 train∩test overlap    : {len(a01_overlap)}"
          f"  {'OK' if not a01_overlap else 'ERROR — OVERLAPPING STEMS'}")
    bonafide_overlap = bonafide_train_stems & bonafide_dev_stems
    print(f"  Bonafide train∩test overlap: {len(bonafide_overlap)}"
          f"  {'OK (expected — different partitions)' if not bonafide_overlap else len(bonafide_overlap)}")

    print()
    print("── Audio target files ───────────────────────────────────────────")
    print(f"  {train_audio_out.name}: {len(train_audio)} lines")
    print(f"  {dev_audio_out.name}:   {len(dev_audio)} lines")
    print()
    print(f"Outputs written to {DATA_DIR}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build exp2 train/test manifests and audio target lists."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for sampling (default: 42)"
    )
    args = parser.parse_args()
    main(seed=args.seed)
