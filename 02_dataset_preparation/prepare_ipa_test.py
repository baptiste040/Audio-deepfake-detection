"""
Build a small D_0244-specific IPA test set:
  - 10 A12 spoof utterances from D_0244, not in target_files_100.txt
  - 5 bonafide utterances from D_0244, not in target_files_100.txt
Saves: 02_dataset_preparation/data/finetune_ipa_test.json
"""
import json
from pathlib import Path

import pandas as pd

REPO_ROOT   = Path(__file__).resolve().parent.parent
TSV_PATH    = REPO_ROOT / "02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv"
TARGET_FILE = REPO_ROOT / "02_dataset_preparation/data/target_files_100.txt"
OUT_PATH    = REPO_ROOT / "02_dataset_preparation/data/finetune_ipa_test.json"

df = pd.read_csv(TSV_PATH, sep=" ",
    names=["SPEAKER_ID","FLAC_FILE","GENDER","CODEC","CODEC_Q",
           "CODEC_SEED","ATTACK_TAG","ATTACK_LABEL","KEY","TMP"])

with open(TARGET_FILE) as f:
    test_stems = {Path(l.strip()).stem for l in f if l.strip()}

d0244 = df[df["SPEAKER_ID"] == "D_0244"]
d0244 = d0244[~d0244["FLAC_FILE"].isin(test_stems)]

spoof_pool    = d0244[d0244["ATTACK_LABEL"] == "A12"]
bonafide_pool = d0244[d0244["KEY"] == "bonafide"]

print(f"D_0244 A12 utterances not in test set:      {len(spoof_pool)}")
print(f"D_0244 bonafide utterances not in test set: {len(bonafide_pool)}")

assert len(spoof_pool)    >= 10, f"Need 10 A12 spoof, only {len(spoof_pool)} available"
assert len(bonafide_pool) >= 5,  f"Need 5 bonafide, only {len(bonafide_pool)} available"

spoof_sel    = spoof_pool.head(10)
bonafide_sel = bonafide_pool.head(5)

records = (
    [{"filename": row.FLAC_FILE, "label": "spoof"   } for _, row in spoof_sel.iterrows()] +
    [{"filename": row.FLAC_FILE, "label": "bonafide"} for _, row in bonafide_sel.iterrows()]
)

with open(OUT_PATH, "w") as f:
    json.dump(records, f, indent=2)

print(f"\nSaved: {OUT_PATH}")
print(f"Total: {len(records)}")
print(f"  Spoof (A12):  {sum(1 for r in records if r['label'] == 'spoof')}")
print(f"  Bonafide:     {sum(1 for r in records if r['label'] == 'bonafide')}")
print(f"\nSpoof breakdown by codec:")
for codec, grp in spoof_sel.groupby("ATTACK_TAG"):
    print(f"  {codec}: {len(grp)}")
