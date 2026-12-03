<p align="center">
  <img src="assets/logo.svg" width="150" alt="Whisper-LoRA logo: a blue waveform with orange adapter caps">
</p>

<h1 align="center">Whisper-LoRA for Indian-Accented English ASR</h1>

<p align="center">
  Parameter-efficient adaptation of <b>Whisper-Base</b> to Indian English speech,<br>
  evaluated with <b>5-fold cross-validation</b> on every clip.
</p>

<p align="center">
  <img alt="Model" src="https://img.shields.io/badge/model-Whisper--Base-2a78d6">
  <img alt="Method" src="https://img.shields.io/badge/method-LoRA%20(PEFT)-eb6834">
  <img alt="Evaluation" src="https://img.shields.io/badge/evaluation-5--fold%20CV-0f172a">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-%E2%89%A52.4-ee4c2c">
  <img alt="Transformers" src="https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-%E2%89%A54.46-f5b700">
</p>

---

## Overview

Whisper-Base is a small, fast speech recogniser, but it makes more errors on Indian-accented English than on the speech it was mostly trained on. This project fine-tunes it with **LoRA** (low-rank adapters, about 4 million trainable parameters on a frozen 74-million-parameter model) and measures, honestly, how much that helps.

Every reported number comes from **out-of-fold** predictions: each clip is transcribed by a model that never trained on that clip's speaker group or recording id.

**Headline results** (corpus word error rate, lower is better):

| Test set | Clips | Whisper-Base | LoRA (this work) | Change |
| --- | ---: | ---: | ---: | ---: |
| IITM English | 31,776 | 38.34% | **29.47%** | −8.87 points (−23% relative) |
| Svarah | 2,219 | 15.22% | **14.49%** | −0.73 points (−5% relative) |

**What this shows**

- LoRA gives a large gain on IITM speech and the gain appears in all 5 folds.
- On Svarah the gain is small but points the same way in every fold. On sentences the model never saw in training it is smaller still (14.96% → 14.51%); most of the Svarah gain is on short prompts repeated across speakers. See [Limitations](#limitations).

## Table of contents

1. [Pipeline](#pipeline)
2. [Method](#method)
3. [Cross-validation design](#cross-validation-design)
4. [Datasets](#datasets)
5. [Results](#results)
6. [Repository structure](#repository-structure)
7. [Installation](#installation)
8. [Usage](#usage)
9. [Limitations](#limitations)
10. [Roadmap](#roadmap)
11. [References](#references)
12. [Author and licence](#author-and-licence)

## Pipeline

```mermaid
flowchart LR
    A["Svarah<br/>2,219 clips"] --> P["Preprocess<br/>clean text, metadata CSV"]
    B["IITM English<br/>31,776 clips"] --> P
    P --> F["Group-disjoint 5-fold split<br/>cv_folds.csv"]
    F --> T["Train LoRA per fold<br/>Whisper-Base frozen"]
    T --> M[("5 fold adapters")]
    F --> E["Evaluate out-of-fold<br/>baseline vs LoRA"]
    M --> E
    C["IndicTIMIT<br/>36,910 clips, test only"] --> S["Evaluate on IndicTIMIT<br/>one fold model per clip"]
    M --> S
    E --> R["WER tables, bootstrap intervals,<br/>per-language charts"]
    S --> R
```

## Method

### Model

```mermaid
flowchart LR
    W["16 kHz audio"] --> L["Log-Mel features"]
    L --> ENC["Whisper-Base encoder<br/>6 layers, frozen"]
    ENC --> DEC["Whisper-Base decoder<br/>6 layers, frozen"]
    DEC --> TXT["Transcript"]
    LORA["LoRA adapters (trained)<br/>r=32, alpha=64<br/>q, k, v, out_proj, fc1, fc2"] -.-> ENC
    LORA -.-> DEC
    TXT --> N["Whisper English normalizer"]
    N --> WER["Corpus WER"]
```

### Training recipe

| Item | Setting |
| --- | --- |
| Base model | `openai/whisper-base` (74M parameters), frozen |
| LoRA | rank 32, alpha 64, dropout 0.1, no bias; on `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2` |
| Trainer | Hugging Face `Seq2SeqTrainer`, 3 epochs |
| Batch | 8 per step, 4 accumulation steps (effective 32) |
| Optimisation | learning rate 2e-4, cosine schedule, 10% warmup, weight decay 0.01, gradient clipping 1.0, AdamW (Trainer default) |
| Precision | bf16 when available, otherwise fp16; gradient checkpointing |
| Data mix per run | every Svarah training clip twice per epoch (different augmentation) + 2,500 IITM clips (at most 2 repeats of a sentence) |
| Augmentation (training only) | speed perturbation ±10% (p = 0.5), Gaussian noise at 15–30 dB SNR (p = 0.3) |
| Checkpoint choice | lowest validation WER, evaluated every half epoch, on held-out Svarah groups |
| Hardware used | one RTX 4050 (6 GB) laptop GPU, features extracted on the fly to save RAM |

### Decoding and metric (identical for baseline and LoRA)

- Language English, task transcribe, `no_repeat_ngram_size=4`, `max_new_tokens = min(225, longest clip in seconds × 7 + 10)`; LoRA weights are merged into the base model before inference.
- **Metric:** corpus-level WER = total word errors ÷ total reference words, using a pure-Python word-level Levenshtein distance. Whisper's `EnglishTextNormalizer` is applied to references and predictions.
- **Significance:** paired bootstrap, 2,000 resamples over whole groups, giving a 95% interval for (baseline WER − LoRA WER).

## Cross-validation design

```mermaid
flowchart TB
    D["All clips, grouped<br/>Svarah: language / state / gender<br/>IITM: recording id"] --> S{"Split whole groups<br/>into 5 folds"}
    S --> LOOP
    subgraph LOOP["Repeat for each fold k = 0..4"]
        direction TB
        TR["Train on the other 4 folds<br/>(IITM sentences of fold k removed)"] --> VA["Validate on held-out Svarah groups<br/>from the training folds"]
        VA --> BEST["Keep the lowest-WER checkpoint"]
        BEST --> TE["Test on fold k only"]
    end
    TE --> OOF["Out-of-fold predictions<br/>every clip tested exactly once"]
```

Why this design:

- Whole groups never straddle folds, so a model is never tested on a speaker group it trained on.
- IITM sentences that appear in a fold's test part are removed from that fold's training data. Svarah sentences are not removed (its prompts repeat across speakers by design); instead results are reported separately for sentences seen and never seen in training.
- The test fold is never used for choosing a checkpoint.
- Fold assignment is saved in [`splits/cv_folds_public.csv`](splits/cv_folds_public.csv) so the exact splits can be reproduced.

## Datasets

> **No audio or transcripts are included in this repository.** Download each dataset from its official source and follow its licence.

| Dataset | Used for | What was used here | Source |
| --- | --- | --- | --- |
| **Svarah** | training, validation, cross-validated testing | 2,219 clips after preprocessing, 19 native languages (the public release lists 6,656 examples, 9.6 hours, 117 speakers; CC BY 4.0) | [Hugging Face](https://huggingface.co/datasets/ai4bharat/Svarah), [GitHub](https://github.com/AI4Bharat/Svarah) |
| **IITM English** | training, validation, cross-validated testing | 31,776 clips, 921 recording ids parsed from file names | [SPRING Lab data page](https://asr.iitm.ac.in/dataset) (stated CC BY 4.0) |
| **IISc IndicTIMIT** | testing only, never trained on | 36,910 clips, 17 speakers, 4 accent groups (Assamese, Bengali, Gujarati, Kannada) | [Paper](https://spire.ee.iisc.ac.in/assets/PDFs/papers_pdf/Chiranjeevi_COCOSDA_2019.pdf), [SPIRE Lab](https://spire.ee.iisc.ac.in) |

IndicTIMIT is read speech: speakers read the same 2,342 TIMIT sentences. It is **not** the SPIRE-SIES corpus ([arXiv:2312.00698](https://arxiv.org/abs/2312.00698)), which is spontaneous speech and is not used here.

**Expected layout** (set `ASR_BASE_DIR` to this folder):

```
ASR_BASE_DIR/
├── processed_svarah_dataset/processed_metadata.csv     (+ audio referenced by file_path)
├── processed_iitm_dataset/processed_metadata.csv       (+ Audio/*.wav)
├── processed_spire_dataset/processed_metadata_iisc.csv
└── raw_data/spire/IISc_IndicTIMIT_<LANG>/<speaker>/*.wav
    └── (each language folder also has transcript_details.txt)
```

**Metadata schema** (one row per clip): `file_id, file_path, original_transcript, cleaned_transcript, primary_language, gender, native_place_state`. For IndicTIMIT the transcript columns are empty; the sentence for clip *n* is the line ending `# n` in the language folder's `transcript_details.txt`, and the script checks this mapping with a short zero-shot test before scoring.

## Results

All numbers: corpus WER, Whisper English normalizer, out-of-fold.

| Test set | Clips | Whisper-Base | LoRA | Change (points) | 95% interval of improvement |
| --- | ---: | ---: | ---: | ---: | --- |
| Svarah, all | 2,219 | 15.22% | 14.49% | −0.73 | +0.20 to +1.32 (53 groups) |
| Svarah, never-seen sentences | 1,916 | 14.96% | 14.51% | −0.45 | not computed |
| Svarah, seen sentences | 303 | 32.28% | 12.97% | −19.31 | not computed |
| IITM, all | 31,776 | 38.34% | 29.47% | −8.87 | +8.31 to +9.96 (921 ids; one id dominates) |
| Svarah and IITM pooled | 33,995 | 36.76% | 28.45% | −8.31 | not applicable |

Averaged over the 19 Svarah native languages (each counted equally): Whisper-Base 15.05%, LoRA 14.28%; LoRA is lower in 14 of 19 languages.

<p align="center">
  <img src="results/charts/cv_wer_by_language_chart.png" width="92%" alt="WER by native language, Whisper-Base versus LoRA">
</p>

<table>
  <tr>
    <td><img src="results/charts/cv_overall_wer_svarah.png" alt="Overall WER on Svarah"></td>
    <td><img src="results/charts/cv_overall_wer_iitm.png" alt="Overall WER on IITM"></td>
  </tr>
</table>

**Per-fold WER** (consistency check):

| Fold | IITM clips | IITM base | IITM LoRA | Svarah clips | Svarah base | Svarah LoRA |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 24,759 | 42.78% | 33.94% | 444 | 12.46% | 12.37% |
| 1 | 1,827 | 22.12% | 14.83% | 445 | 15.49% | 14.46% |
| 2 | 1,730 | 21.65% | 11.52% | 446 | 15.61% | 15.47% |
| 3 | 1,730 | 19.49% | 10.25% | 442 | 17.37% | 15.98% |
| 4 | 1,730 | 21.05% | 11.72% | 442 | 15.14% | 14.07% |

### IndicTIMIT (test only)

| Test set | Clips | Whisper-Base | LoRA | Change (points) |
| --- | ---: | ---: | ---: | ---: |
| IndicTIMIT | 36,910 | _fill from `results/spire_summary.txt`_ | _fill_ | _fill_ |

Full details, per-group tables and the worst cases are in [`results/`](results/).

## Repository structure

```
.
├── assets/
│   └── logo.svg
├── scripts/
│   ├── finetune_whisper_lora_cv.py     # builds folds, trains the 5 LoRA models
│   ├── evaluate_whisper_lora_cv.py     # out-of-fold evaluation on Svarah and IITM
│   ├── plot_cv_overall.py              # two-bar overall WER charts
│   ├── evaluate_spire_cv.py            # IndicTIMIT evaluation (imports the module above)
│   └── archive/                        # earlier iterations (v1 to v4), kept for history
├── results/
│   ├── charts/                         # PNG figures
│   └── *.csv, *_summary.txt            # summary tables
├── splits/
│   └── cv_folds_public.csv             # fold of every clip, no transcripts
├── requirements.txt
└── .gitignore
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # install the CUDA build of PyTorch first for GPU training
```

A CUDA GPU is required for training (a CPU run was projected at about 168 hours). Evaluation also runs on a GPU; on CPU it is very slow.

## Usage

Set the data folder once (Windows PowerShell shown; use `export` on Linux or macOS):

```powershell
$env:ASR_BASE_DIR = "D:\path\to\data"
```

1. **Train the 5 cross-validated LoRA models** (one process per fold, finished folds are skipped, so it is resumable):
   ```bash
   python scripts/finetune_whisper_lora_cv.py
   ```
   Options: `--fold k` (one fold), `--final` (one model on all data, which cannot be scored fairly), `--force` (retrain).
2. **Evaluate on Svarah and IITM** (writes `cv_whisper_lora/results/`):
   ```bash
   python scripts/evaluate_whisper_lora_cv.py
   ```
3. **Overall charts**:
   ```bash
   python scripts/plot_cv_overall.py
   ```
4. **IndicTIMIT evaluation**: first the sanity check, then the full run:
   ```bash
   python scripts/evaluate_spire_cv.py --check
   python scripts/evaluate_spire_cv.py
   ```
   Options: `--max N` (random subset), `--all-folds` (score every clip with all 5 models, 5× slower), `--raw-dir PATH` (use a local copy of the audio, much faster than a network or cloud drive).

## Limitations

- **Svarah groups are proxies.** Svarah has no speaker id, so groups are language, state and gender; intervals are over 53 such groups.
- **Repeated prompts.** Svarah prompts repeat across speakers, so some test sentences were seen in training. Most of the Svarah gain is on those short prompts; on never-seen sentences it is 0.45 points.
- **IITM is dominated by one recording id** (about 23,000 of 31,776 clips, about 72%, all in fold 0). IITM results should be read per fold, and the id may not be a single speaker.
- **Tuning bias.** The recipe (data mix, learning rate, epochs) was chosen in earlier rounds while Svarah test results were visible, so Svarah numbers may be slightly optimistic.
- **Pooled WER is mostly IITM** (about 93% of clips); use the Svarah and IndicTIMIT numbers for accent claims.
- **IndicTIMIT text is TIMIT.** Whisper may have seen similar text in its own training, and every speaker reads the same 2,342 sentences, so text variety is low.
- **Scope.** Hindi-English code-switching is not evaluated.

## Roadmap

- [x] Group-disjoint 5-fold cross-validation on Svarah and IITM
- [x] Bootstrap significance, per-language and per-fold analysis
- [x] IndicTIMIT test-only evaluation script with a transcript sanity check
- [ ] Final IndicTIMIT results table
- [ ] Bootstrap interval for never-seen Svarah sentences
- [ ] Re-split the dominant IITM recording id and rerun the folds
- [ ] Hindi-English evaluation
- [ ] Ablations: LoRA rank, IITM mix size, epochs

## References

- A. Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), 2022. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- E. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- T. Javed et al., *Svarah: Evaluating English ASR Systems on Indian Accents*, Interspeech 2023. [arXiv:2305.15760](https://arxiv.org/abs/2305.15760)
- C. Yarra et al., *Indic TIMIT and Indic English lexicon*, 22nd Oriental COCOSDA, 2019. [PDF](https://spire.ee.iisc.ac.in/assets/PDFs/papers_pdf/Chiranjeevi_COCOSDA_2019.pdf)
- N. Gupta et al. (SPRING Lab, IIT Madras), *SPRING-INX: A Multilingual Indian Language Speech Corpus*, 2023. [arXiv:2310.14654](https://arxiv.org/abs/2310.14654)

## Author and licence

**Ashwath Hegde**, M. S. Ramaiah Institute of Technology (MSRIT), Computer Science and Engineering (AI and ML).

Code: add a `LICENSE` file before publishing. The datasets keep their own licences (Svarah and the IITM data are stated as CC BY 4.0); attribute them as their pages require.