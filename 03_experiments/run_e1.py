"""
E1 — Zero-shot CTC, 20 prompts, 100 utterances
Outputs: results/experiments/e1/run_{i}.json  +  e1_summary.json
"""
import json, statistics, torch, torchaudio, soundfile as sf, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
AUDIO_DIR   = Path("/home/allainb/asvspoof5/audio/flac_D")
TSV_PATH    = ROOT / "02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv"
TARGET_FILE = ROOT / "02_dataset_preparation/data/target_files_100.txt"
PROMPTS     = ROOT / "prompts/e1_prompts.json"
OUT_DIR     = ROOT / "results/experiments/e1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_TOKENS  = 800

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(TSV_PATH, sep=" ",
    names=["SPEAKER_ID","FLAC_FILE","GENDER","CODEC","CODEC_Q",
           "CODEC_SEED","ATTACK_TAG","ATTACK_LABEL","KEY","TMP"])
with open(TARGET_FILE) as f:
    targets = [Path(l.strip()).stem for l in f]
prompts = json.load(open(PROMPTS))

# ── Load CTC model ────────────────────────────────────────────────────────────
print("Loading wav2vec2 CTC model...")
bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
ctc_model = bundle.get_model()
labels    = bundle.get_labels()
ctc_model.eval()
print("Ready.\n")

# ── Load LLM ─────────────────────────────────────────────────────────────────
print("Loading LLM...")
model_id  = "meta-llama/Llama-3.1-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model     = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
model.eval()
print("LLM ready.\n")

def extract_ctc(flac_path):
    audio, sr = sf.read(str(flac_path))
    if audio.ndim > 1: audio = audio.mean(axis=1)
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    if sr != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)
    with torch.inference_mode():
        emissions, _ = ctc_model(waveform)
    tokens = torch.argmax(emissions[0], dim=-1)
    return "".join(labels[t] for t in tokens)[:MAX_TOKENS]

def query_llm(system_prompt: str, stream: str) -> str:
    user_content = "RAW TOKEN STREAM: \"" + stream + "\"\n\nJSON RESPONSE:"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_content},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    return tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

def compute_metrics(results_dict):
    tp = fp = tn = fn = 0
    for entry in results_dict.values():
        true  = entry["true_label"]
        pred  = entry["prediction"]
        if true == "spoof"    and pred == "Fake": tp += 1
        elif true == "spoof"  and pred == "Real": fn += 1
        elif true == "bonafide" and pred == "Fake": fp += 1
        elif true == "bonafide" and pred == "Real": tn += 1
    total_spoof    = tp + fn
    total_bonafide = fp + tn
    smr = fn / total_spoof    if total_spoof    > 0 else 0.0  # spoof miss rate
    far = fp / total_bonafide if total_bonafide > 0 else 0.0  # false alarm rate
    bal_acc = 1 - (smr + far) / 2
    eer = (smr + far) / 2
    return {"smr": smr, "far": far, "bal_acc": bal_acc, "eer": eer,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}

# ── Main loop — 20 prompts ────────────────────────────────────────────────────
all_metrics = []

for p_idx, sys_prompt in enumerate(prompts):
    out_file = OUT_DIR / f"run_{p_idx:02d}.json"
    if out_file.exists():
        run_results = json.load(open(out_file))
        print(f"[Prompt {p_idx+1}/20] Already done — loading")
    else:
        run_results = {}

    print(f"\n[Prompt {p_idx+1}/20] Running on {len(targets)} files...")

    for i, fname in enumerate(targets):
        if fname in run_results:
            continue
        flac_path = AUDIO_DIR / f"{fname}.flac"
        if not flac_path.exists():
            print(f"  MISSING {fname}")
            continue
        row = df[df["FLAC_FILE"] == fname].iloc[0]
        print(f"  [{i+1}/{len(targets)}] {fname} | {row.KEY}", end=" ... ", flush=True)

        stream = extract_ctc(flac_path)
        raw    = query_llm(sys_prompt, stream)
        try:
            parsed = json.loads(raw[raw.index("{"):raw.rindex("}")+1])
            pred   = parsed.get("prediction", "UNKNOWN")
            conf   = float(parsed.get("confidence", 0.5))
            print(f"-> {pred}")
        except Exception as e:
            pred, conf = "PARSE_ERROR", 0.5
            print(f"-> ERROR: {e}")

        run_results[fname] = {
            "true_label": row.KEY,
            "attack":     row.ATTACK_LABEL,
            "prediction": pred,
            "confidence": conf,
            "ctc_stream": stream
        }
        json.dump(run_results, open(out_file, "w"), indent=2)

    metrics = compute_metrics(run_results)
    metrics["prompt_id"] = p_idx
    all_metrics.append(metrics)
    print(f"  -> EER={metrics['eer']:.3f} | BalAcc={metrics['bal_acc']:.3f}")

# ── Summary ───────────────────────────────────────────────────────────────────
summary = {
    "experiment": "E1",
    "n_prompts":  len(all_metrics),
    "per_run":    all_metrics,
    "mean": {
        "eer":     statistics.mean(m["eer"]     for m in all_metrics),
        "bal_acc": statistics.mean(m["bal_acc"] for m in all_metrics),
        "smr":     statistics.mean(m["smr"]     for m in all_metrics),
        "far":     statistics.mean(m["far"]     for m in all_metrics),
    },
    "stdev": {
        "eer":     statistics.stdev(m["eer"]     for m in all_metrics),
        "bal_acc": statistics.stdev(m["bal_acc"] for m in all_metrics),
    }
}
json.dump(summary, open(OUT_DIR / "e1_summary.json", "w"), indent=2)
print(f"\n=== E1 SUMMARY ===")
print(f"Mean EER:      {summary['mean']['eer']:.3f} ± {summary['stdev']['eer']:.3f}")
print(f"Mean BalAcc:   {summary['mean']['bal_acc']:.3f} ± {summary['stdev']['bal_acc']:.3f}")
print(f"Mean SMR:      {summary['mean']['smr']:.3f}")
print(f"Mean FAR:      {summary['mean']['far']:.3f}")
