import torch
import numpy as np
import soundfile as sf
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

# ── Parameters ────────────────────────────────────────────────
SAMPLE_RATE = 16000
MODEL_ID    = "facebook/wav2vec2-lv-60-espeak-cv-ft"
AUDIO_PATH  = "01_phoneme_extraction/test.wav"

# ── 1. Load audio file ────────────────────────────────────────
print("Loading audio file...")
audio, sr = sf.read(AUDIO_PATH)
if audio.ndim == 2:
    audio = audio.mean(axis=1)
if sr != SAMPLE_RATE:
    raise ValueError(f"Expected 16kHz audio, got {sr}Hz. Run: ffmpeg -i input.wav -ar 16000 output.wav")
print(f"Audio loaded — {len(audio)/sr:.1f} seconds")

# ── 2. Load model ─────────────────────────────────────────────
print("Loading model...")
processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
model     = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)
model.eval()
print("Model loaded")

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

print("\nExtracted phoneme sequence:")
print(phonemes)