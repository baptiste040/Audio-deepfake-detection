"""
Build a 1000-utterance fine-tuning set:
  - 500 A12 spoof (balanced AC1/AC2/AC3), speakers != D_0244
  - 500 bonafide, speakers != D_0244
  - no overlap with target_files_100.txt
Saves: 02_dataset_preparation/data/finetune_train_files.json
"""
import json
import random
from pathlib import Path

import pandas as pd

REPO_ROOT   = Path(__file__).resolve().parent.parent
TSV_PATH    = REPO_ROOT / "02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv"
TARGET_FILE = REPO_ROOT / "02_dataset_preparation/data/target_files_100.txt"
OUT_PATH    = REPO_ROOT / "02_dataset_preparation/data/finetune_train_files.json"

SEED        = 42
N_SPOOF     = 500
N_BONAFIDE  = 500
CODECS      = ["AC1", "AC2", "AC3"]

random.seed(SEED)

df = pd.read_csv(TSV_PATH, sep=" ",
    names=["SPEAKER_ID","FLAC_FILE","GENDER","CODEC","CODEC_Q",
           "CODEC_SEED","ATTACK_TAG","ATTACK_LABEL","KEY","TMP"])

with open(TARGET_FILE) as f:
    test_stems = {Path(l.strip()).stem for l in f if l.strip()}

df = df[~df["FLAC_FILE"].isin(test_stems)]
df = df[df["SPEAKER_ID"] != "D_0244"]

# ── 500 A12 spoof, balanced across codecs ────────────────────────────────────
per_codec = N_SPOOF // len(CODECS)   # 166 each; remainder handled below
spoof_frames = []
remainder = N_SPOOF

for codec in CODECS:
    pool = df[(df["ATTACK_LABEL"] == "A12") & (df["ATTACK_TAG"] == codec)]
    n = min(per_codec, len(pool))
    spoof_frames.append(pool.sample(n=n, random_state=SEED))
    remainder -= n

# distribute any leftover slots across codecs with capacity
if remainder > 0:
    for codec in CODECS:
        if remainder == 0:
            break
        pool = df[(df["ATTACK_LABEL"] == "A12") & (df["ATTACK_TAG"] == codec)]
        already = spoof_frames[CODECS.index(codec)]
        extra_pool = pool[~pool["FLAC_FILE"].isin(already["FLAC_FILE"])]
        n = min(remainder, len(extra_pool))
        if n > 0:
            spoof_frames.append(extra_pool.sample(n=n, random_state=SEED))
            remainder -= n

spoof_df = pd.concat(spoof_frames).drop_duplicates(subset="FLAC_FILE")

# ── 500 bonafide ─────────────────────────────────────────────────────────────
bonafide_pool = df[df["KEY"] == "bonafide"]
bonafide_df   = bonafide_pool.sample(n=N_BONAFIDE, random_state=SEED)

# ── Combine and save ─────────────────────────────────────────────────────────
records = (
    [{"filename": row.FLAC_FILE, "label": "spoof"   } for _, row in spoof_df.iterrows()] +
    [{"filename": row.FLAC_FILE, "label": "bonafide"} for _, row in bonafide_df.iterrows()]
)
random.shuffle(records)

with open(OUT_PATH, "w") as f:
    json.dump(records, f, indent=2)

# ── Summary ──────────────────────────────────────────────────────────────────
n_spoof    = sum(1 for r in records if r["label"] == "spoof")
n_bonafide = sum(1 for r in records if r["label"] == "bonafide")
speakers   = set()
for _, row in spoof_df.iterrows():
    speakers.add(row.SPEAKER_ID)
for _, row in bonafide_df.iterrows():
    speakers.add(row.SPEAKER_ID)

print(f"Output: {OUT_PATH}")
print(f"Total utterances : {len(records)}")
print(f"  Bonafide       : {n_bonafide}")
print(f"  Spoof (A12)    : {n_spoof}")
print(f"Unique speakers  : {len(speakers)}")
print()
print("A12 spoof breakdown by codec:")
for codec in CODECS:
    n = sum(1 for _, r in spoof_df.iterrows() if r.ATTACK_TAG == codec)
    print(f"  {codec}: {n}")
