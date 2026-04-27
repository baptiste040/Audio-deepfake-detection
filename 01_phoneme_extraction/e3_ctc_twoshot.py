import json, torch, torchaudio, requests, pandas as pd, soundfile as sf
from pathlib import Path

AUDIO_DIR   = Path("/home/allainb/asvspoof5/audio/flac_D")
TSV_PATH    = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv")
TARGET_FILE = Path("/home/allainb/phoneme-deepfake-detection/02_dataset_preparation/data/target_files.txt")
OUTPUT      = Path("/home/allainb/phoneme-deepfake-detection/results/ctc/e3_twoshot_results.json")
OLLAMA_URL  = "http://localhost:11434/api/generate"
MODEL       = "llama3"
MAX_TOKENS  = 800
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(TSV_PATH, sep=" ", names=["SPEAKER_ID","FLAC_FILE","GENDER","CODEC","CODEC_Q","CODEC_SEED","ATTACK_TAG","ATTACK_LABEL","KEY","TMP"])

print("Loading wav2vec2...")
bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
model  = bundle.get_model()
labels = bundle.get_labels()
model.eval()
print("Ready.\n")

def extract_ctc(flac_path):
    audio, sr = sf.read(flac_path)
    if audio.ndim > 1: audio = audio.mean(axis=1)
    waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    if sr != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)
    with torch.inference_mode():
        emissions, _ = model(waveform)
    tokens = torch.argmax(emissions[0], dim=-1)
    return "".join(labels[t] for t in tokens)[:MAX_TOKENS]

PROMPT = """You are a Forensic Acoustic Analyst detecting voice deepfakes from raw CTC token streams.
"-" = silence/blank. Repeated chars = sound duration.

IMPORTANT: Silence alone is NOT sufficient evidence. Analyze BOTH silence structure AND timing variability inside voiced regions (letter clusters).

### EXAMPLE 1 — BONAFIDE:
Raw Stream: "--TH-E-||-O--T-H-ERR||-P-R-E--S----EN--CE-||------IN-||-HH-ER-||HH----A-NN-D--S|||--------------------------------------"
Analysis: Long irregular silence gaps (|||). Inside voiced regions, phoneme cluster lengths vary organically. Natural breathing pattern.
Label: Real

### EXAMPLE 2 — BONAFIDE:
Raw Stream: "-----S-AI-DD||THHEE|-O-LL-D|||L--A---D---Y-|||------WWRR---A-T-H----F--UL----L-YY||||-----------------------------------"
Analysis: Massive pauses between words (||||). High variance between short consonant clusters and long vowel runs. Messy and organic.
Label: Real

### EXAMPLE 3 — SPOOF:
Raw Stream: "----IT''S|-TH----A--T||||---SSHE||HAD-|-F-O--SS--A--G--AN||LO-OKED|AT||HIS-SENCE|ON||IISS|OW-N-||-----E---V---ERRR-|----"
Analysis: Dense phoneme packing, minimal silence. Uniform cluster spacing. No natural breathing gaps. Synthetic rhythm.
Label: Fake

### EXAMPLE 4 — SPOOF:
Raw Stream: "----FRRE--E----B---OA-R-|THAT|||HE||S-CHHO--O-L---||--SE---E-M-ED--||-----T-O-||B-E-||HIISS||P-AR--T--I--C---U-LL-ARR|||"
Analysis: Regular word-boundary patterns. Consistent letter-to-silence ratio. Blocky uniform phoneme durations throughout.
Label: Fake

DECISION RULES:
- Do NOT classify as Real based on silence alone.
- Examine timing variability INSIDE voiced regions.
- If phoneme durations are blocky and uniform despite irregular silences -> Fake

Return STRICT JSON only: { "prediction": "Real" or "Fake", "confidence": 0.0-1.0, "reasoning": "..." }"""

def query(stream):
    prompt = PROMPT + "\n\nRAW TOKEN STREAM: \"" + stream + "\"\n\nJSON RESPONSE:"
    resp = requests.post(OLLAMA_URL, json={"model": MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0}}, timeout=180)
    return resp.json()["response"]

results = json.load(open(OUTPUT)) if OUTPUT.exists() else {}
with open(TARGET_FILE) as f:
    targets = [Path(l.strip()).stem for l in f]

for i, fname in enumerate(targets):
    if fname in results:
        print(f"[{i+1}/60] SKIP {fname}")
        continue
    flac_path = AUDIO_DIR / f"{fname}.flac"
    if not flac_path.exists():
        print(f"[{i+1}/60] MISSING {fname}")
        continue
    row = df[df["FLAC_FILE"] == fname].iloc[0]
    print(f"[{i+1}/60] {fname} | {row.KEY}", end=" ... ", flush=True)
    stream = extract_ctc(flac_path)
    raw = query(stream)
    try:
        parsed = json.loads(raw[raw.index("{"):raw.rindex("}")+1])
        pred = parsed.get("prediction","UNKNOWN")
        conf = float(parsed.get("confidence", 0.5))
        print(f"-> {pred} ({conf})")
    except Exception as e:
        pred, conf = "PARSE_ERROR", 0.5
        print(f"-> ERROR: {e}")
    results[fname] = {"true_label": row.KEY, "attack": row.ATTACK_LABEL, "prediction": pred, "confidence": conf, "ctc_stream": stream}
    json.dump(results, open(OUTPUT,"w"), indent=2)

print(f"\nE3 done: {len(results)} entries")
