"""
Extract CTC token streams (WAV2VEC2_ASR_BASE_960H) for the fine-tuning set.

Usage:
    python extract_ctc_finetune.py \
        --manifest  02_dataset_preparation/data/finetune_train_files.json \
        --audio-dir /tmp/flac_D/flac_D \
        --output    results/phonemes/ctc_sequences_finetune.json

    # Multiple audio directories (searched in order):
    python extract_ctc_finetune.py \
        --manifest  02_dataset_preparation/data/finetune_train_files.json \
        --audio-dir /tmp/exp2_audio/flac_T \
        --audio-dir /tmp/exp2_audio/flac_D \
        --output    results/phonemes/ctc_sequences_finetune.json

Output schema: {"D_0000012345": {"ctc_stream": "...", "label": "bonafide"}, ...}
Resumable: filenames already present in the output JSON are skipped.
"""
import argparse
import json
import sys
import torch
import torchaudio
import soundfile as sf
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_EVERY = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract CTC token streams using WAV2VEC2_ASR_BASE_960H"
    )
    parser.add_argument(
        "--manifest", required=True, type=Path,
        help="Path to input JSON manifest (list of {filename, label} dicts)"
    )
    parser.add_argument(
        "--audio-dir", dest="audio_dirs", required=True,
        action="append", type=Path, metavar="DIR",
        help="Directory to search for <filename>.flac (can be given multiple times)"
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="Output JSON path"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=800,
        help="Maximum CTC token characters to keep per file (default: 800)"
    )
    return parser.parse_args()


def find_flac(fname: str, audio_dirs: List[Path]) -> Optional[Path]:
    for d in audio_dirs:
        candidate = d / f"{fname}.flac"
        if candidate.exists():
            return candidate
    return None


def extract_ctc(flac_path: Path, bundle, ctc_model, labels, max_tokens: int) -> str:
    audio, sr = sf.read(str(flac_path))
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    if sr != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)
    with torch.inference_mode():
        emissions, _ = ctc_model(waveform)
    tokens = torch.argmax(emissions[0], dim=-1)
    return "".join(labels[t] for t in tokens)[:max_tokens]


def main() -> None:
    args = parse_args()

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Load input manifest ───────────────────────────────────────────────────
    with open(args.manifest) as f:
        finetune_list = json.load(f)

    # ── Resume: load existing output ─────────────────────────────────────────
    if output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        print(f"Resuming — {len(results)}/{len(finetune_list)} already done.")
    else:
        results = {}

    remaining = [e for e in finetune_list if e["filename"] not in results]
    if not remaining:
        print("All files already extracted.")
        sys.exit(0)

    # ── Load CTC model ────────────────────────────────────────────────────────
    print("Loading wav2vec2 CTC model...")
    bundle    = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    ctc_model = bundle.get_model()
    labels    = bundle.get_labels()
    ctc_model.eval()
    print("Ready.\n")

    # ── Main loop ─────────────────────────────────────────────────────────────
    n_ok      = 0
    n_missing = 0
    n_err     = 0
    total     = len(remaining)

    for entry in tqdm(remaining, desc="Extracting CTC", unit="file"):
        fname = entry["filename"]
        label = entry["label"]

        flac_path = find_flac(fname, args.audio_dirs)
        if flac_path is None:
            tqdm.write(f"MISSING: {fname}")
            n_missing += 1
            continue

        try:
            stream = extract_ctc(flac_path, bundle, ctc_model, labels, args.max_tokens)
        except Exception as e:
            tqdm.write(f"ERROR {fname}: {e}")
            n_err += 1
            continue

        results[fname] = {"ctc_stream": stream, "label": label}
        n_ok += 1

        if n_ok % CHECKPOINT_EVERY == 0:
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            tqdm.write(f"processed {n_ok}/{total}")

    # ── Final write ───────────────────────────────────────────────────────────
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_bonafide = sum(1 for v in results.values() if v["label"] == "bonafide")
    n_spoof    = sum(1 for v in results.values() if v["label"] == "spoof")

    print(f"\nDone.")
    print(f"  Saved         : {output_path}")
    print(f"  Total in file : {len(results)}")
    print(f"  Bonafide      : {n_bonafide}")
    print(f"  Spoof         : {n_spoof}")
    print(f"  Processed     : {n_ok}")
    print(f"  Skipped (not found): {n_missing}")
    if n_err:
        print(f"  Errors        : {n_err}")


if __name__ == "__main__":
    main()
