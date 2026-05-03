"""
E4 — Zero-shot CUPE IPA, 20 prompts, 100 utterances
Outputs: results/experiments/e4/run_{i:02d}.json  +  e4_summary.json
"""
import json, requests, statistics
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
CUPE_FILE = Path("/home/allainb/phoneme-deepfake-detection/results/phonemes/cupe_sequences_100.json")
PROMPTS   = Path("/home/allainb/phoneme-deepfake-detection/prompts/e4_prompts.json")
OUT_DIR   = Path("/home/allainb/phoneme-deepfake-detection/results/experiments/e4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL      = "llama3"

# ── Load data ─────────────────────────────────────────────────────────────────
sequences = json.load(open(CUPE_FILE))
targets   = list(sequences.keys())
prompts   = json.load(open(PROMPTS))

print(f"Loaded {len(targets)} CUPE sequences, {len(prompts)} prompts.\n")

def query_llm(system_prompt, sequence):
    full_prompt = system_prompt + "\n\nIPA PHONEME SEQUENCE: \"" + sequence + "\"\n\nJSON RESPONSE:"
    resp = requests.post(OLLAMA_URL,
        json={"model": MODEL, "prompt": full_prompt,
              "stream": False, "options": {"temperature": 0}},
        timeout=180)
    return resp.json()["response"]

def compute_metrics(results_dict):
    tp = fp = tn = fn = 0
    for entry in results_dict.values():
        true = entry["true_label"]
        pred = entry["prediction"]
        if true == "spoof"      and pred == "Fake": tp += 1
        elif true == "spoof"    and pred == "Real": fn += 1
        elif true == "bonafide" and pred == "Fake": fp += 1
        elif true == "bonafide" and pred == "Real": tn += 1
    total_spoof    = tp + fn
    total_bonafide = fp + tn
    smr = fn / total_spoof    if total_spoof    > 0 else 0.0
    far = fp / total_bonafide if total_bonafide > 0 else 0.0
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
        print(f"[Prompt {p_idx+1}/20] Resuming ({len(run_results)}/{len(targets)} done)")
    else:
        run_results = {}

    print(f"\n[Prompt {p_idx+1}/20] Running on {len(targets)} files...")

    for i, fname in enumerate(targets):
        if fname in run_results:
            continue
        entry = sequences[fname]
        print(f"  [{i+1}/{len(targets)}] {fname} | {entry['true_label']}", end=" ... ", flush=True)

        raw = query_llm(sys_prompt, entry["cupe_sequence"])
        try:
            parsed = json.loads(raw[raw.index("{"):raw.rindex("}")+1])
            pred   = parsed.get("prediction", "UNKNOWN")
            conf   = float(parsed.get("confidence", 0.5))
            print(f"-> {pred}")
        except Exception as e:
            pred, conf = "PARSE_ERROR", 0.5
            print(f"-> ERROR: {e}")

        run_results[fname] = {
            "true_label":      entry["true_label"],
            "attack":          entry["attack"],
            "prediction":      pred,
            "confidence":      conf,
            "cupe_sequence":   entry["cupe_sequence"],
        }
        json.dump(run_results, open(out_file, "w"), indent=2)

    metrics = compute_metrics(run_results)
    metrics["prompt_id"] = p_idx
    all_metrics.append(metrics)
    print(f"  -> EER={metrics['eer']:.3f} | BalAcc={metrics['bal_acc']:.3f}")

# ── Summary ───────────────────────────────────────────────────────────────────
summary = {
    "experiment": "E4",
    "n_prompts": len(all_metrics),
    "per_run": all_metrics,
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
json.dump(summary, open(OUT_DIR / "e4_summary.json", "w"), indent=2)
print(f"\n=== E4 SUMMARY ===")
print(f"Mean EER:      {summary['mean']['eer']:.3f} ± {summary['stdev']['eer']:.3f}")
print(f"Mean BalAcc:   {summary['mean']['bal_acc']:.3f} ± {summary['stdev']['bal_acc']:.3f}")
print(f"Mean SMR:      {summary['mean']['smr']:.3f}")
print(f"Mean FAR:      {summary['mean']['far']:.3f}")
