import torch
import sounddevice as sd
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

# ── Parameters ────────────────────────────────────────────────
SAMPLE_RATE = 16000   # Wav2Vec2 expects 16kHz audio
DURATION    = 5       # seconds to record
MODEL_ID    = "facebook/wav2vec2-lv-60-espeak-cv-ft"

# ── 1. Record from microphone ─────────────────────────────────
print(f"Speak for {DURATION} seconds...")
audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)
sd.wait()  # wait until recording is done
audio = audio.squeeze()  # (N, 1) → (N,)
print("✅ Recording done")

# ── 2. Load model ─────────────────────────────────────────────
print("Loading model (first time = ~1GB download)...")
processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
model     = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
model.eval()
print("✅ Model loaded")

# ── 3. Inference ──────────────────────────────────────────────
inputs = processor(
    audio,
    sampling_rate=SAMPLE_RATE,
    return_tensors="pt"
)

with torch.no_grad():
    logits = model(**inputs).logits

# ── 4. CTC decoding → phonemes ────────────────────────────────
predicted_ids = torch.argmax(logits, dim=-1)
phonemes = processor.decode(predicted_ids[0])

print("\n Extracted phoneme sequence:")
print(phonemes)