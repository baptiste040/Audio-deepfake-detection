import json, requests
from pathlib import Path

IPA_PATH   = Path("/home/allainb/phoneme-deepfake-detection/results/phonemes/ipa_sequences_full.json")
OUTPUT     = Path("/home/allainb/phoneme-deepfake-detection/results/phonemes/ipa_zeroshot_results_full.json")
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL      = "llama3"

with open(IPA_PATH) as f:
    ipa_data = json.load(f)

# Reprendre depuis où on s'est arrêté
if OUTPUT.exists():
    with open(OUTPUT) as f:
        results = json.load(f)
    print(f"Reprise — {len(results)} resultats existants")
else:
    results = {}

SYSTEM_PROMPT = """You are a Forensic Phonetician. You analyze IPA phoneme sequences extracted from speech audio to detect voice deepfakes.

You will be given a sequence of IPA phoneme symbols extracted from an audio file.
Each symbol represents a distinct sound unit (phone) in the order it was produced.

WHAT TO LOOK FOR:

Signatures of REAL human speech:
1. Natural coarticulation — phoneme transitions are smooth and contextually influenced
2. Organic variability — similar phonemes appear in slightly different forms depending on context
3. Natural phoneme distribution — vowels and consonants appear in expected proportions for English

Signatures of SYNTHETIC speech (unit-selection TTS):
1. Abrupt phoneme transitions — phones appear as isolated units with no coarticulation
2. Unusual phoneme combinations — sequences that would not naturally occur in fluent speech
3. Tonal markers or foreign phoneme symbols mixed with English phonemes (e.g. markers like 5, tone numbers, or non-English IPA symbols)
4. Repetitive phoneme patterns — same short sequences repeated unnaturally

IMPORTANT: Focus on the phoneme symbols themselves and their combinations, not on silence or rhythm.

Return STRICT JSON only: { "prediction": "Real" or "Fake", "confidence": 0.0-1.0, "reasoning": "..." }"""

def query_llm(ipa_sequence):
    prompt = SYSTEM_PROMPT + "\n\nIPA PHONEME SEQUENCE: \"" + ipa_sequence + "\"\n\nJSON RESPONSE:"
    payload = {"model": MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0}}
    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    return resp.json()["response"]

items = list(ipa_data.items())

for i, (fname, entry) in enumerate(items):
    if fname in results:
        print(f"[{i+1}/60] SKIP {fname} (deja traite)")
        continue

    true_label = entry["true_label"]
    ipa_seq    = entry["ipa_sequence"]

    print(f"[{i+1}/60] {fname} | {true_label}", end=" ... ", flush=True)

    try:
        raw_response = query_llm(ipa_seq)
        start  = raw_response.index("{")
        end    = raw_response.rindex("}") + 1
        parsed = json.loads(raw_response[start:end])
        prediction = parsed.get("prediction", "UNKNOWN")
        confidence = float(parsed.get("confidence", 0.5))
        reasoning  = parsed.get("reasoning", "")
        print(f"-> {prediction} (conf={confidence})")
    except Exception as e:
        prediction = "PARSE_ERROR"
        confidence = 0.5
        reasoning  = str(e)
        print(f"-> PARSE_ERROR: {e}")

    results[fname] = {
        "true_label": true_label,
        "attack":     entry["attack"],
        "prediction": prediction,
        "confidence": confidence,
        "reasoning":  reasoning,
        "ipa_sequence": ipa_seq
    }

    # Sauvegarde apres chaque fichier
    with open(OUTPUT, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nTermine : {len(results)}/60")
