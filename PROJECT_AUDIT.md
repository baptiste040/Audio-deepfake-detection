# Audit complet du projet — phoneme-deepfake-detection

> Généré le 2026-05-07. Destiné à briefer un LLM tiers sur l'état complet du projet.

---

## 1. Objectif de recherche

Détecter les **voice deepfakes** en analysant uniquement des **séquences de phonèmes** extraites du signal audio — sans accéder aux features acoustiques brutes (spectrogramme, MFCC, etc.). L'idée centrale : encoder l'audio en tokens phonémiques (texte symbolique), puis demander à un LLM de classer l'utterance en **bonafide** (voix humaine) ou **spoof** (synthèse TTS/VC).

Deux représentations phonémiques sont explorées :
- **CTC stream** : flux de caractères bruts produits par un modèle wav2vec2 (ex. `--HEL--LO---||---WORRLD--`)
- **CUPE IPA** : séquence de symboles IPA discrets produits par CUPE-2i (ex. `h ɛ l oʊ noise w ɜː l d`)

---

## 2. Dataset — ASVspoof5 (Track 1, Développement)

| Propriété | Valeur |
|-----------|--------|
| Fichier metadata | `02_dataset_preparation/data/ASVspoof5.dev.track_1.tsv` |
| Total utterances | 140 950 |
| Bonafide | 31 334 |
| Spoof | 109 616 |
| Speakers | 785 |
| Attack types | A09, A10, A11, A12, A13, A14, A15, A16 (8 systèmes TTS/VC) |
| Format audio | FLAC 16 kHz, mono |
| Chemin audio | `/home/allainb/asvspoof5/audio/flac_D/` (externe au repo) |

**Format du TSV** (espace-séparé, sans header) :
```
SPEAKER_ID  FLAC_FILE  GENDER  CODEC  CODEC_Q  CODEC_SEED  ATTACK_TAG  ATTACK_LABEL  KEY  TMP
```
- `KEY` : `bonafide` ou `spoof`
- `ATTACK_LABEL` : `bonafide` ou `A09`–`A16`

### Sous-ensemble utilisé : Speaker D_0244

Tous les expériences utilisent uniquement les utterances du speaker **D_0244** :
- 50 bonafide + 480 spoof (8 × 60 par attack type)
- Le 100-sample set de travail contient 50 bonafide + 50 spoof, **tous les spoof sont A12**
- Fichiers liste : `target_files_100.txt`, `target_files.txt` (60), `target_files_full.txt`

---

## 3. Structure du dépôt

```
phoneme-deepfake-detection/
├── 01_phoneme_extraction/
│   ├── extract_phonemes.py          # Test unitaire CUPE sur 1 fichier
│   ├── extract_phonemes_batch.py    # Extraction CUPE sur 60 fichiers (early)
│   ├── extract_phonemes_cupe.py     # Extraction CUPE sur 100 fichiers (principal)
│   ├── ipa_llm_zeroshot.py          # LLM zeroshot via Ollama (early exp)
│   ├── e2_ctc_oneshot.py            # CTC 1-shot via Ollama (early exp)
│   └── e3_ctc_twoshot.py            # CTC 2-shot via Ollama (early exp)
│
├── 02_dataset_preparation/
│   ├── data/
│   │   ├── ASVspoof5.dev.track_1.tsv  # Metadata complète (140 950 lignes)
│   │   ├── target_files.txt           # 60 fichiers (early experiments)
│   │   ├── target_files_100.txt       # 100 fichiers (expériences principales)
│   │   ├── target_files_full.txt      # ~110 fichiers (version intermédiaire)
│   │   ├── train_files.json           # Généré par prepare_test_set.py
│   │   └── test_files.json            # 10 held-out (5 bon + 5 spoof)
│   └── prepare_test_set.py            # Sélection stratifiée du test set + extraction CUPE
│
├── 03_experiments/
│   ├── run_e1.py   # E1 : zero-shot CTC, 20 prompts × 100 uttrs
│   ├── run_e2.py   # E2 : 1-shot CTC, 100 permutations × 100 uttrs
│   ├── run_e3.py   # E3 : 2-shot CTC, 100 permutations × 100 uttrs
│   └── run_e4.py   # E4 : zero-shot CUPE IPA, 20 prompts × 100 uttrs
│
├── 04_finetuning/
│   └── finetune_lora.py   # QLoRA fine-tuning de Llama-3 8B sur CUPE sequences
│
├── 05_evaluation/         # Vide (à implémenter)
│
├── prompts/
│   ├── e1_prompts.json        # 20 system prompts pour E1 (CTC zeroshot)
│   ├── e4_prompts.json        # 20 system prompts pour E4 (CUPE zeroshot)
│   ├── e2_permutations.json   # 100 paires (bonafide_file, spoof_file) pour E2
│   └── e3_permutations.json   # 100 paires de paires pour E3
│
└── results/
    ├── phonemes/
    │   ├── cupe_sequences_100.json       # 100 séquences CUPE extraites (dataset principal)
    │   ├── ipa_sequences.json            # 60 séquences (early)
    │   ├── ipa_sequences_full.json       # 110 séquences (intermédiaire)
    │   ├── ipa_zeroshot_results.json     # Résultats Ollama early (60 samples)
    │   └── ipa_zeroshot_results_full.json # Résultats Ollama (110 samples)
    ├── ctc/
    │   ├── zero_shot_results.json        # CTC zeroshot Ollama (60 samples)
    │   ├── e2_oneshot_results.json       # CTC 1-shot Ollama (60 samples)
    │   └── e3_twoshot_results.json       # CTC 2-shot Ollama (60 samples)
    └── experiments/                      # VIDE — résultats E1-E4 pas encore générés
```

---

## 4. Stack technique

### 4.1 Extraction phonémique — CUPE-2i

| Propriété | Valeur |
|-----------|--------|
| Modèle | `Tabahi/CUPE-2i` (HuggingFace Hub) |
| Checkpoint | `en_libri1000_uj01d_e199_val_GER=0.2307.ckpt` |
| Entrée | Audio 16 kHz mono (float32) |
| Fenêtrage | `slice_windows(audio_batch, 16000, 120ms, 80ms stride)` |
| Sortie | Logits par frame → argmax → décodage CTC (collapse doublons) |
| Symboles | IPA + token `noise` pour silence/bruit |
| Longueur séquence moyenne | ~350 tokens (bonafide) / ~374 tokens (spoof) |

**Pipeline d'extraction** (identique dans tous les scripts) :
```python
audio_batch  = waveform.unsqueeze(0)              # [1, 1, T]
windowed     = windowing.slice_windows(audio_batch, 16000, 120, 80)
b, n, w      = windowed.shape
windows_flat = windowed.reshape(-1, w)

with torch.no_grad():
    logits_ph, _ = extractor.predict(windows_flat, return_embeddings=False, groups_only=False)

preds = torch.argmax(logits_ph, dim=-1).cpu().numpy().flatten()
# collapse consecutive duplicates (CTC-style)
symbols = []; prev = None
for idx in preds:
    if idx != prev:
        symbols.append(idx2phone.get(int(idx), str(idx)))
        prev = idx
return " ".join(symbols)
```

### 4.2 Extraction phonémique — CTC (wav2vec2)

| Propriété | Valeur |
|-----------|--------|
| Modèle | `torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H` |
| Sortie | Stream de caractères A-Z + `-` (silence) à ~50 fps |
| Tronqué à | 800 caractères |
| Exemple | `"-----S-AI-DD\|\|THHEE\|-O-LL-D\|\|\|L--A---D---Y-"` |

### 4.3 LLM — Expériences principales (E1–E4)

| Propriété | Valeur |
|-----------|--------|
| Modèle | `unsloth/llama-3-8b-Instruct` |
| Chargement | HuggingFace `AutoModelForCausalLM`, `torch.float16`, `device_map="auto"` |
| Inférence | `model.generate(**inputs, max_new_tokens=256, do_sample=False)` (greedy) |
| Format | Chat template via `tokenizer.apply_chat_template()` |
| Output attendu | JSON strict : `{"prediction": "Real"/"Fake", "confidence": 0.0–1.0, "reasoning": "..."}` |

### 4.4 LLM — Expériences early (Ollama)

| Propriété | Valeur |
|-----------|--------|
| Modèle | `llama3` via Ollama local |
| URL | `http://localhost:11434/api/generate` |
| Temperature | 0 |

### 4.5 Finetuning — QLoRA

| Propriété | Valeur |
|-----------|--------|
| Base model | `meta-llama/Meta-Llama-3-8B-Instruct` (fallback: `Qwen/Qwen2.5-7B-Instruct`) |
| Quantisation | 4-bit NF4 (`BitsAndBytesConfig`) |
| LoRA r | 16, alpha=32, dropout=0.05 |
| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Training | SFTTrainer + `DataCollatorForCompletionOnlyLM` |
| Epochs | 5, batch=4, grad_accum=4 (effective batch=16) |
| LR | 2e-4, cosine scheduler |
| Environnement cible | EURECOM JupyterHub, GPU GH200 MIG 2g.36gb (36 GB VRAM) |
| Max seq length | 512 tokens |
| Format SFT | `system → user (phoneme seq) → assistant ("bonafide"/"spoof")` |
| Loss | Uniquement sur le token de réponse (completion-only masking) |
| Train set | 100 utterances (cupe_sequences_100.json) |
| Test set | 10 held-out (prepare_test_set.py, stratified, seed=42) |

---

## 5. Design expérimental

### E1 — Zero-shot CTC (run_e1.py)

- **Feature** : CTC stream (wav2vec2)
- **Prompting** : 20 system prompts différents (e1_prompts.json)
- **Éval** : 100 utterances × 20 prompts = 2 000 prédictions
- **Outputs** : `results/experiments/e1/run_00.json` … `run_19.json` + `e1_summary.json`

### E2 — 1-shot CTC (run_e2.py)

- **Feature** : CTC stream
- **Prompting** : 100 permutations (e2_permutations.json), chaque perm = 1 exemple bonafide + 1 spoof dans le prompt
- **Éval** : 100 utterances × 100 permutations = 10 000 prédictions
- **CTC cache** : les streams sont mis en cache en mémoire pour éviter re-extraction

### E3 — 2-shot CTC (run_e3.py)

- **Feature** : CTC stream
- **Prompting** : 100 permutations (e3_permutations.json), chaque perm = 2 exemples bonafide + 2 spoof
- **Éval** : 100 utterances × 100 permutations = 10 000 prédictions
- **Règles explicites** dans le prompt : "silence alone is NOT sufficient", "examine timing variability INSIDE voiced regions"

### E4 — Zero-shot CUPE IPA (run_e4.py)

- **Feature** : Séquences IPA CUPE (pre-extraites, chargées depuis cupe_sequences_100.json)
- **Prompting** : 20 system prompts différents (e4_prompts.json)
- **Éval** : 100 utterances × 20 prompts = 2 000 prédictions
- **Pas d'extraction audio** : utilise les séquences déjà calculées

### Métriques utilisées (communes à tous les runners)

```python
SMR  = FN / (TP + FN)   # Spoof Miss Rate (spoof classé comme Real)
FAR  = FP / (FP + TN)   # False Alarm Rate (bonafide classé comme Fake)
EER  = (SMR + FAR) / 2  # Equal Error Rate (proxy, pas le vrai EER)
BalAcc = 1 - (SMR + FAR) / 2
```

Positif = **Fake** (spoof), Négatif = **Real** (bonafide).

---

## 6. Résultats obtenus (expériences early, Ollama)

> Les expériences principales E1–E4 n'ont pas encore été lancées (dossier `results/experiments/` vide).

| Expérience | n | EER | BalAcc | SMR | FAR | Notes |
|------------|---|-----|--------|-----|-----|-------|
| CTC zero-shot (Ollama) | 60 | 0.533 | 0.467 | 0.633 | 0.433 | Pire que random |
| CTC 1-shot (Ollama) | 60 | 0.500 | 0.500 | 0.000 | 1.000 | Tout prédit Fake |
| CTC 2-shot (Ollama) | 60 | 0.483 | 0.517 | 0.933 | 0.033 | Presque tout Real |
| CUPE IPA zero-shot (Ollama) | 110 | 0.468 | 0.532 | 0.833 | 0.102 | Légèrement mieux |

**Observation** : tous les résultats sont proches ou inférieurs au hasard (EER=0.5). Le LLM a tendance à se polariser sur une classe (biais de prédiction fort), suggérant que les features phonémiques actuelles ne portent pas suffisamment d'information discriminante *visible* pour un LLM sans fine-tuning.

---

## 7. Données extraites disponibles

### `results/phonemes/cupe_sequences_100.json`

Format :
```json
{
  "D_XXXXXXXXXX": {
    "true_label": "bonafide" | "spoof",
    "attack": "bonafide" | "A12",
    "cupe_sequence": "h ɛ l oʊ noise w ɜː l d noise ..."
  }
}
```
- 100 entrées : 50 bonafide, 50 spoof (A12)
- Longueur moyenne : ~350 tokens bonafide, ~374 tokens spoof

---

## 8. Environnements d'exécution

| Contexte | Machine | GPU |
|----------|---------|-----|
| Développement / debug | WSL2 (Windows, Linux 6.6.87.2) | CPU ou GPU local |
| Expériences principales (E1–E4) | EURECOM JupyterHub | GH200 MIG 2g.36gb (36 GB VRAM) |
| Early experiments (Ollama) | Machine locale | Ollama local |

---

## 9. Dépendances Python (inférées du code)

```
torch
torchaudio
soundfile
pandas
transformers
peft
trl
datasets
scikit-learn
huggingface_hub
numpy
requests  # Ollama experiments
bitsandbytes  # QLoRA
```

---

## 10. État actuel et prochaines étapes

### Fait
- [x] Infrastructure d'extraction phonémique (CUPE-2i + wav2vec2 CTC)
- [x] 100 séquences CUPE extraites et sauvegardées
- [x] Prompts designés pour E1–E4 (20 + 20 zero-shot, 100+100 permutations pour 1-shot et 2-shot)
- [x] Runners expérimentaux E1–E4 prêts (avec résumé automatique)
- [x] Script de fine-tuning QLoRA complet (finetune_lora.py)
- [x] Script de préparation du test set (prepare_test_set.py)
- [x] Validation préliminaire sur 60 samples via Ollama

### À faire
- [ ] Lancer E1, E2, E3, E4 sur le cluster EURECOM (sur les 100 utterances, avec le vrai LLaMA 3 8B local)
- [ ] Implémenter `05_evaluation/` : agrégation des métriques cross-expériences
- [ ] Préparer le test set (10 held-out) via `prepare_test_set.py --audio-dir ...`
- [ ] Lancer le fine-tuning QLoRA (finetune_lora.py) sur le cluster
- [ ] Évaluer le modèle fine-tuné sur le test set
- [ ] Comparer E1/E2/E3/E4 (prompting) vs fine-tuning

### Questions ouvertes
- Les features CTC/CUPE portent-elles vraiment de l'information discriminante pour distinguer A12 du bonafide ?
- Le biais de classe dans les early results est-il dû au prompt, au modèle, ou à l'absence de signal réel ?
- Le fine-tuning sur 100 exemples (très peu) peut-il généraliser à d'autres attack types ?
- Est-ce que croiser CUPE + CTC en feature engineering améliorerait les résultats ?

---

## 11. Fichiers clés à lire en priorité

| Fichier | Pourquoi |
|---------|----------|
| `01_phoneme_extraction/extract_phonemes_cupe.py` | Pipeline d'extraction CUPE de référence |
| `03_experiments/run_e1.py` | Runner complet avec métriques (modèle pour tous les runners) |
| `04_finetuning/finetune_lora.py` | Fine-tuning complet avec QLoRA |
| `02_dataset_preparation/prepare_test_set.py` | Sélection du test set held-out |
| `results/phonemes/cupe_sequences_100.json` | Données d'entrainement disponibles |
| `prompts/e1_prompts.json` | 20 prompts CTC zero-shot |
| `prompts/e4_prompts.json` | 20 prompts CUPE IPA zero-shot |
