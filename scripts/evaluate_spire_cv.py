"""
Zero-shot Whisper-Base vs the 5 cross-validated LoRA models on the SPIRE dataset (never used in training).

USAGE:
    python scripts\\evaluate_spire_cv.py --check       # 60-clip transcript alignment sanity check
    python scripts\\evaluate_spire_cv.py --skip-check  # each clip scored by ONE fold model (~2.5 hrs)
    python scripts\\evaluate_spire_cv.py --skip-check --all-folds  # all 5 fold models per clip (~7.5 hrs)
    python scripts\\evaluate_spire_cv.py --max 3000    # random subset of 3000 clips

Outputs go to <BASE_DIR>\\cv_whisper_lora\\results\\spire\\ .
"""
import os
import re
import sys
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
import torch
import librosa
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from peft import PeftModel

import evaluate_whisper_lora_cv as E  # reuses metrics & paths from Svarah / IITM CV

warnings.filterwarnings("ignore")

BASE_DIR = E.BASE_DIR
CV_DIR = E.CV_DIR
SPIRE_DIR = os.path.join(BASE_DIR, "processed_spire_dataset")
RAW_DIR = os.path.join(BASE_DIR, "raw_data", "spire")
OUT_DIR = os.path.join(E.RES_DIR, "spire")
N_FOLDS = E.N_FOLDS
BATCH_SIZE = E.BATCH_SIZE
DEVICE = E.DEVICE
DTYPE = E.DTYPE
SEED = 42

SPIRE_CSV_CANDIDATES = [
    os.path.join(SPIRE_DIR, "processed_metadata_iisc.csv"),
    os.path.join(SPIRE_DIR, "processed_metadata.csv"),
]

PATH_COL = None
TEXT_COL = None
GROUP_COLS = None
TRANSCRIPT_CSV = None
SIDECAR_EXTS = [".txt", ".TXT", ".lab", ".trn", ".text"]
MAX_GROUPS_IN_CHART = 30

PATH_CANDS = ["file_path", "filepath", "audio_filepath", "audio_path", "path", "audio", "wav", "filename", "file_name", "file"]
TEXT_CANDS = ["cleaned_transcript", "transcript", "transcription", "text", "sentence", "original_transcript", "normalized_text", "label"]
GROUP_CANDS = [
    "speaker_id", "speaker", "spk_id", "spk", "primary_language", "native_language", "mother_tongue",
    "language", "accent", "gender", "region", "state", "native_place_state", "age_group", "domain", "category"
]

BASE_C, LORA_C = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

FID_RE = re.compile(r"^([A-Za-z]+\d+)_IISc_IndicTIMIT_\1_(\d+)$")
DETAIL_RE = re.compile(r"^\s*(\S+)\s*#\s*(.*?)\s*#\s*(\d+)\s*$")
_DETAILS = {}


# ---------------------------------------------------------------- fast inference with live status
def run_batched_inference(model, processor, file_paths, desc):
    """Skips the slow Google Drive duration pre-scan and shows live progress."""
    n = len(file_paths)
    predictions = [""] * n
    model.eval()

    print(f"  [{desc}] Model ready on {DEVICE}. Starting inference on {n:,} clips (batch_size={BATCH_SIZE})...", flush=True)
    t0 = time.time()
    processed = 0
    skipped = 0

    bar = tqdm(range(0, n, BATCH_SIZE), desc=desc, unit="batch", dynamic_ncols=True)
    for i in bar:
        end = min(i + BATCH_SIZE, n)
        audio, kept = [], []
        for j in range(i, end):
            try:
                y, _ = librosa.load(file_paths[j], sr=16000)
                audio.append(y)
                kept.append(j)
            except Exception:
                skipped += 1
        if not audio:
            continue

        max_dur = min(max(len(y) for y in audio) / 16000, 30.0)
        feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE, dtype=DTYPE)
        with torch.no_grad():
            ids = model.generate(
                feats,
                language="english",
                task="transcribe",
                max_new_tokens=min(225, int(max_dur * 7) + 10),
                no_repeat_ngram_size=4,
            )
        for j, text in zip(kept, processor.batch_decode(ids, skip_special_tokens=True)):
            predictions[j] = text.strip()

        processed += len(kept)
        bar.set_postfix(clips=f"{processed:,}/{n:,}", skipped=skipped)

    elapsed = (time.time() - t0) / 60.0
    print(f"  [{desc}] Finished {processed:,}/{n:,} clips in {elapsed:.1f} min (skipped={skipped}).", flush=True)
    return predictions


# ---------------------------------------------------------------- IndicTIMIT helpers
def lang_dir(lang):
    if not os.path.isdir(RAW_DIR):
        return None
    for d in sorted(os.listdir(RAW_DIR)):
        if d.startswith("IISc_IndicTIMIT_") and d.upper().endswith("_" + str(lang).upper()):
            return os.path.join(RAW_DIR, d)
    return None


def relocate_indictimit(df):
    if "file_id" not in df.columns or "primary_language" not in df.columns:
        return df
    new_paths = []
    for fid, lang, cur in zip(df["file_id"], df["primary_language"], df["file_path"]):
        m = FID_RE.match(str(fid))
        ld = lang_dir(lang) if m else None
        if os.path.exists(cur) or not m or ld is None:
            new_paths.append(cur)
        else:
            spk, n = m.groups()
            new_paths.append(os.path.join(ld, spk, f"IISc_IndicTIMIT_{spk}_{n}.wav"))
    df = df.copy()
    df["file_path"] = new_paths
    return df


def indictimit_text(lang, fid):
    m = FID_RE.match(str(fid))
    ld = lang_dir(lang)
    if not m or ld is None:
        return ""
    if ld not in _DETAILS:
        d = {}
        f = os.path.join(ld, "transcript_details.txt")
        if os.path.exists(f):
            with open(f, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    mm = DETAIL_RE.match(line)
                    if mm:
                        d[int(mm.group(3))] = mm.group(2)
        _DETAILS[ld] = d
    return _DETAILS[ld].get(int(m.group(2)), "")


def sanity_check(df, processor, normalizer, cached_preds=None, n=60):
    sub_idx = df.sample(n=min(n, len(df)), random_state=SEED).index
    sub = df.loc[sub_idx]
    if cached_preds is not None:
        preds = [cached_preds[i] for i in sub_idx]
    else:
        print("Loading Whisper-Base for 60-clip sanity check...", flush=True)
        base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base", torch_dtype=DTYPE).to(DEVICE)
        preds = run_batched_inference(base, processor, sub["file_path"].tolist(), "Sanity check")
        del base
        torch.cuda.empty_cache()

    hyp = [normalizer(x).strip() if x else "" for x in preds]
    e, nr = E.count_errors(sub["ref_norm"].tolist(), hyp)
    w = E.corpus_wer(e, nr)
    print(f"\nSanity check on {len(sub)} clips: Whisper-Base WER = {w * 100:.1f}%", flush=True)
    for r, h in list(zip(sub["ref_norm"], hyp))[:6]:
        print(f"  REF: {r}\n  HYP: {h}\n", flush=True)
    return w


# ---------------------------------------------------------------- data loading
def pick(columns, cands):
    low = {c.lower(): c for c in columns}
    for c in cands:
        if c in low:
            return low[c]
    return None


def resolve_audio(p):
    s = str(p).replace("\\", "/")
    if os.path.isabs(s) and os.path.exists(s):
        return s
    rel = s.lstrip("./")
    for root in (SPIRE_DIR, os.path.join(SPIRE_DIR, "Audio"), os.path.join(SPIRE_DIR, "audio"),
                 os.path.join(SPIRE_DIR, "wavs"), BASE_DIR):
        for cand in (os.path.join(root, *rel.split("/")), os.path.join(root, os.path.basename(rel))):
            if os.path.exists(cand):
                return cand
    return s


def read_sidecar(wav):
    stem = os.path.splitext(wav)[0]
    for ext in SIDECAR_EXTS:
        if os.path.exists(stem + ext):
            with open(stem + ext, encoding="utf-8", errors="ignore") as f:
                t = f.read().strip()
            return re.sub(r"^\d+\s+\d+\s+", "", t)
    return ""


def fill_transcripts(df, tc):
    have = df[tc].notna() & (df[tc].astype(str).str.strip() != "")
    if have.mean() >= 0.5:
        return df, tc
    print(f"Transcript column '{tc}' is empty for {1 - have.mean():.0%} of rows; searching fallback sources...", flush=True)
    if TRANSCRIPT_CSV:
        t = pd.read_csv(TRANSCRIPT_CSV)
        kc = pick(t.columns, ["file_id", "file_name", "filename", "utt_id", "id", "file_path", "path", "file"])
        xc = pick(t.columns, TEXT_CANDS)
        if kc is None or xc is None:
            sys.exit(f"TRANSCRIPT_CSV needs a clip-name column and a text column; found {list(t.columns)}")
        key = lambda v: os.path.splitext(os.path.basename(str(v).replace("\\", "/")))[0]
        m = dict(zip(t[kc].apply(key), t[xc]))
        df["_text"] = df["file_path"].apply(lambda p: m.get(key(p), ""))
        src = "TRANSCRIPT_CSV"
    else:
        if "file_id" in df.columns and "primary_language" in df.columns:
            df["_text"] = [indictimit_text(l, f) for l, f in zip(df["primary_language"], df["file_id"])]
            src = r"transcript_details.txt in raw_data\spire"
        if "_text" not in df.columns or (df["_text"].astype(str).str.strip() != "").mean() < 0.5:
            df["_text"] = df["file_path"].apply(read_sidecar)
            src = "sidecar files next to .wav"
    got = (df["_text"].astype(str).str.strip() != "").mean()
    print(f"Found text for {got:.0%} of clips from {src}.", flush=True)
    if got < 0.5:
        sys.exit("NO REFERENCE TRANSCRIPTS FOUND for SPIRE. Set TRANSCRIPT_CSV or place .txt sidecars next to .wav files.")
    return df, "_text"


def load_spire(normalizer, max_clips):
    spire_csv = next((p for p in SPIRE_CSV_CANDIDATES if os.path.exists(p)), None)
    if spire_csv is None:
        sys.exit("SPIRE CSV not found. Checked:\n  " + "\n  ".join(SPIRE_CSV_CANDIDATES))

    print(f"Reading SPIRE metadata: {spire_csv}", flush=True)
    raw = pd.read_csv(spire_csv)
    print(f"SPIRE CSV: {len(raw):,} rows. Columns: {list(raw.columns)}", flush=True)
    pc = PATH_COL or pick(raw.columns, PATH_CANDS)
    tc = TEXT_COL or pick(raw.columns, TEXT_CANDS)
    if pc is None or tc is None:
        sys.exit(f"Could not detect audio/transcript columns (path={pc}, text={tc}). Set PATH_COL and TEXT_COL.")

    gcols = GROUP_COLS or [c for c in GROUP_CANDS if c in {x.lower() for x in raw.columns}]
    gcols = [pick(raw.columns, [g.lower()]) for g in gcols]
    gcols = [g for g in gcols if g and g not in (pc, tc) and 2 <= raw[g].nunique() <= max(60, len(raw) // 5)]
    print(f"Using audio='{pc}', transcript='{tc}', groups={gcols}", flush=True)

    df = raw.copy()
    print("Resolving audio paths on disk...", flush=True)
    df["file_path"] = df[pc].apply(resolve_audio)
    df = relocate_indictimit(df)
    ok = df["file_path"].apply(os.path.exists)
    if "primary_language" in df.columns:
        rep = pd.DataFrame({"lang": df["primary_language"], "found": ok}).groupby("lang")["found"].agg(["sum", "size"])
        print("Audio found per language:", ", ".join(f"{k} {int(r['sum'])}/{int(r['size'])}" for k, r in rep.iterrows()), flush=True)
    if (~ok).any():
        print(f"Warning: {int((~ok).sum())} of {len(df)} audio files not found (first missing: {df.loc[~ok, 'file_path'].iloc[0]})", flush=True)

    df = df[ok].drop_duplicates(subset="file_path").copy()
    df, tc = fill_transcripts(df, tc)
    if pick(raw.columns, ["speaker_id", "speaker", "spk_id", "spk"]) is None and "file_id" in df.columns:
        spk = df["file_id"].astype(str).str.extract(r"^([A-Za-z]+\d+)_")[0]
        if spk.notna().mean() > 0.9:
            df["speaker"] = spk
            gcols = ["speaker"] + [g for g in gcols if g != "speaker"]
            print(f"Speaker ID extracted from file_id: {spk.nunique()} speakers.", flush=True)

    print("Normalizing reference transcripts...", flush=True)
    df["ref_norm"] = df[tc].apply(lambda t: "" if pd.isna(t) else normalizer(str(t)).strip())
    df = df[df["ref_norm"] != ""].reset_index(drop=True)
    if max_clips and len(df) > max_clips:
        df = df.sample(n=max_clips, random_state=SEED).reset_index(drop=True)
    df = df.sort_values("file_path").reset_index(drop=True)
    print(f"{len(df):,} SPIRE clips ready for scoring.", flush=True)
    return df, gcols


# ---------------------------------------------------------------- charts
def two_bar_chart(base, lora, title, out):
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(["Whisper-Base\n(Zero-Shot)", "Whisper-LoRA\n(Fine-Tuned)"], [base, lora], color=[BASE_C, LORA_C], width=0.7)
    top = max(10, (int(max(base, lora) / 5) + 2) * 5)
    ax.set_ylim(0, top)
    ax.set_ylabel("Word Error Rate (WER) %", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", color="#d0d0d0", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for b, v in zip(bars, (base, lora)):
        ax.text(b.get_x() + b.get_width() / 2, v + top * 0.015, f"{v:.2f}%", ha="center", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def group_chart(rows, title, subtitle, footnote, out):
    vals = [v * 100 for r in rows for v in (r[2], r[3]) if not np.isnan(v)]
    vmax = max(vals) if vals else 10.0
    step = 10 if vmax > 40 else 5 if vmax > 15 else 2
    vtop = max(step, step * int(np.ceil(vmax / step)))

    W, PITCH, BAR_H, GAP, TOP, SEP = 1180, 34, 11, 2, 150, 22
    plot_h = PITCH * len(rows) + SEP
    H = TOP + plot_h + 90
    X0, X1 = 250, 830
    xv = lambda v: X0 + (v / vtop) * (X1 - X0)

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    F = {"family": "DejaVu Sans"}

    def text(x, y, s, size, color, weight="normal", ha="left"):
        ax.text(x, y, s, fontsize=size * 0.72, color=color, fontweight=weight, ha=ha, va="baseline", **F)

    def bar(x0, x1, y0, y1, color, r=4):
        if x1 - x0 <= 2 * r:
            ax.add_patch(Rectangle((x0, y0), max(x1 - x0, 1), y1 - y0, facecolor=color, edgecolor="none"))
            return
        v = [(x0, y0), (x1 - r, y0), (x1, y0), (x1, y0 + r), (x1, y1 - r), (x1, y1), (x1 - r, y1), (x0, y1), (x0, y0)]
        c = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(v, c), facecolor=color, edgecolor="none", lw=0))

    text(40, 46, title, 22, INK, "bold")
    text(40, 70, subtitle, 12.5, INK2)
    lx = 40
    for label, color in (("Whisper-Base zero-shot", BASE_C), ("LoRA fine-tuned", LORA_C)):
        ax.add_patch(Rectangle((lx, 92), 12, 12, facecolor=color, edgecolor="none"))
        text(lx + 19, 103, label, 12.5, INK2)
        lx += 19 + len(label) * 7.2 + 30
    text(X1 + 30, TOP - 12, "Base \u2192 LoRA  (change, pts)", 11, MUTED)

    yb = TOP + plot_h
    for t in range(0, int(vtop) + 1, step):
        if t > 0:
            ax.plot([xv(t)] * 2, [TOP - 6, yb], color=GRID, lw=0.72, solid_capstyle="butt", zorder=0)
        text(xv(t), yb + 22, str(t), 11, MUTED, ha="center")
    ax.plot([X0, X0], [TOP - 6, yb], color=BASELINE, lw=0.72, zorder=1)
    text((X0 + X1) / 2, yb + 46, "Corpus WER (%)", 11.5, INK2, ha="center")

    y = TOP
    for i, (label, n, b, l) in enumerate(rows):
        if i == 1:
            ax.plot([40, W - 40], [y + SEP / 2 - 4] * 2, color=GRID, lw=0.72, zorder=0)
            y += SEP
        yc = y + PITCH / 2
        top = yc - (BAR_H * 2 + GAP) / 2
        w = "bold" if i == 0 else "normal"
        text(X0 - 14, yc - 1, str(label)[:26], 12.5, INK, w, ha="right")
        text(X0 - 14, yc + 12, f"n={n:,}", 10, MUTED, ha="right")
        bar(X0, xv(b * 100), top, top + BAR_H, BASE_C)
        bar(X0, xv(l * 100), top + BAR_H + GAP, top + 2 * BAR_H + GAP, LORA_C)
        d = (l - b) * 100
        sign = "\u2212" if d < 0 else "+"
        text(X1 + 30, yc + 4, f"{b * 100:.1f} \u2192 {l * 100:.1f}   ({sign}{abs(d):.1f})", 12, INK, w)
        y += PITCH
    text(40, H - 20, footnote, 10, MUTED)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- analysis
def analyze(df, gcols, mode_text, fold_wers, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))

    b, l = E.corpus_wer(df["err_base"], df["nref"]), E.corpus_wer(df["err_lora"], df["nref"])
    P("=" * 64)
    P(f"SPIRE RESULTS ({len(df):,} clips, {int(df['nref'].sum()):,} reference words; {mode_text})")
    P("=" * 64)
    P(f"Whisper-Base zero-shot: {b * 100:.2f}%")
    P(f"LoRA fine-tuned       : {l * 100:.2f}%   (change {(l - b) * 100:+.2f} points; negative = LoRA better)")
    if fold_wers:
        P("LoRA WER per fold     : {} -> mean {:.2f}%, range {:.2f}-{:.2f}%".format(
            ", ".join(f"{w * 100:.2f}" for w in fold_wers),
            np.mean(fold_wers) * 100, min(fold_wers) * 100, max(fold_wers) * 100))

    spk = next((c for c in gcols if "spk" in c.lower() or "speaker" in c.lower()), None)
    work = df.copy()
    if spk:
        work["_bg"], unit = work[spk].astype(str), "speakers"
    else:
        work["_bg"], unit = np.arange(len(work)).astype(str), "clips (no speaker column)"
    lo, hi, pb, k = E.paired_bootstrap(work, "_bg")
    P(f"95% CI of IMPROVEMENT (base - LoRA; bootstrap over {k} {unit}): [{lo:+.2f}, {hi:+.2f}] pts; LoRA better in {pb * 100:.0f}%")

    rw = max(int(df["nref"].sum()), 1)
    base_len_ratio = df["base_n"].str.split().str.len().sum() / rw
    lora_len_ratio = (df["lora_words_sum"] / df["n_models"]).sum() / rw
    P(f"Prediction / reference length: baseline {base_len_ratio:.2f} | LoRA {lora_len_ratio:.2f}")

    base_empty = int((df["base_n"] == "").sum())
    lora_empty = float((df["lora_empty_sum"] / df["n_models"]).sum())
    P(f"Empty predictions: baseline {base_empty} | LoRA {lora_empty:.1f}")

    base_long = int((df["base_n"].str.split().str.len() / df["nref"].clip(lower=1) > 3).sum())
    lora_long = float((df["lora_long_sum"] / df["n_models"]).sum())
    P(f"Outputs >3x ref length: baseline {base_long} | LoRA {lora_long:.1f}")

    w = df.copy()
    w["base_row_wer"] = w["err_base"] / w["nref"].clip(lower=1)
    w["lora_row_wer"] = w["err_lora"] / w["nref"].clip(lower=1)
    w["delta"] = w["lora_row_wer"] - w["base_row_wer"]
    w.sort_values("delta", ascending=False).head(15)[
        ["file_path", "ref_norm", "base_n", "lora_n", "base_row_wer", "lora_row_wer"]
    ].to_csv(os.path.join(out_dir, "spire_worst_cases.csv"), index=False)
    P("Saved spire_worst_cases.csv")

    two_bar_chart(b * 100, l * 100, f"Overall ASR Performance on SPIRE ({len(df):,} clips)",
                  os.path.join(out_dir, "spire_overall_wer.png"))
    P("Saved spire_overall_wer.png")

    for g in gcols:
        rows = []
        for key, d in df.groupby(g):
            gb, gl = E.corpus_wer(d["err_base"], d["nref"]), E.corpus_wer(d["err_lora"], d["nref"])
            rows.append({g: key, "clips": len(d), "ref_words": int(d["nref"].sum()),
                         "baseline_wer": gb, "lora_wer": gl, "change_points": (gl - gb) * 100})
        tab = pd.DataFrame(rows).sort_values("clips", ascending=False).reset_index(drop=True)
        safe = "".join(ch if ch.isalnum() else "_" for ch in g)
        tab.to_csv(os.path.join(out_dir, f"spire_wer_by_{safe}.csv"), index=False)
        P("")
        P(f"By {g} ({len(tab)} groups): LoRA lower in {int((tab['lora_wer'] < tab['baseline_wer']).sum())} of {len(tab)}; "
          f"macro avg: base {tab['baseline_wer'].mean() * 100:.2f}% | LoRA {tab['lora_wer'].mean() * 100:.2f}%")

        shown = tab.head(MAX_GROUPS_IN_CHART).sort_values("baseline_wer", ascending=False)
        chart_rows = [("All SPIRE", len(df), b, l)] + [
            (r[g], int(r["clips"]), r["baseline_wer"], r["lora_wer"]) for _, r in shown.iterrows()
        ]
        note = "Models never trained on SPIRE. "
        if len(tab) > MAX_GROUPS_IN_CHART:
            note += f"Showing {MAX_GROUPS_IN_CHART} largest of {len(tab)} groups (all in CSV). "
        note += "Small groups are noisy (n shown)."
        group_chart(chart_rows, f"Whisper-Base vs LoRA on SPIRE: WER by {g}",
                    f"Corpus WER (%), lower is better. {mode_text[0].upper() + mode_text[1:]}.",
                    note, os.path.join(out_dir, f"spire_wer_by_{safe}.png"))
        P(f"Saved spire_wer_by_{safe}.png / .csv")

    with open(os.path.join(out_dir, "spire_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-folds", action="store_true", help="score every clip with all 5 fold models (5x slower)")
    ap.add_argument("--max", type=int, default=None, help="score only a random subset of this many clips")
    ap.add_argument("--check", action="store_true", help="only run the 60-clip transcript sanity check, then stop")
    ap.add_argument("--skip-check", action="store_true", help="skip the 60-clip sanity check")
    a = ap.parse_args()

    print("Loading WhisperProcessor...", flush=True)
    processor = WhisperProcessor.from_pretrained("openai/whisper-base", language="english", task="transcribe")
    normalizer = EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)
    df, gcols = load_spire(normalizer, a.max)

    if a.check:
        w = sanity_check(df, processor, normalizer)
        print("Looks right (WER roughly 10-45%)." if w < 0.6 else "WER is too high: transcript mapping is likely wrong.")
        return

    avail = [k for k in range(N_FOLDS) if os.path.isdir(os.path.join(CV_DIR, f"fold{k}_final"))]
    if not avail:
        sys.exit(f"No trained fold models found in {CV_DIR}. Run finetune_whisper_lora_cv.py first.")
    print(f"Device: {DEVICE} | Precision: {DTYPE} | Folds found: {avail}", flush=True)

    os.makedirs(os.path.join(OUT_DIR, "cache"), exist_ok=True)
    tag = f"max{a.max}" if a.max else "full"

    # 1. Zero-shot baseline
    base_cache = os.path.join(OUT_DIR, "cache", f"baseline_{tag}.csv")
    preds = E.load_cached(base_cache, df, "baseline_prediction")
    if preds is not None:
        print(f"Loaded {len(preds):,} cached baseline predictions from {os.path.basename(base_cache)}", flush=True)

    if not a.skip_check:
        w = sanity_check(df, processor, normalizer, cached_preds=preds)
        if w > 0.8:
            sys.exit(f"Sanity check failed (WER {w * 100:.0f}%). Transcript mapping is likely wrong. Use --skip-check to override.")

    if preds is None:
        print(f"\n[Step 1/{len(avail) + 1}] Loading zero-shot Whisper-Base onto {DEVICE}...", flush=True)
        base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base", torch_dtype=DTYPE).to(DEVICE)
        preds = run_batched_inference(base, processor, df["file_path"].tolist(), "Baseline")
        del base
        torch.cuda.empty_cache()
        pd.DataFrame({"file_path": df["file_path"], "baseline_prediction": preds}).to_csv(base_cache, index=False)
        print(f"  Saved baseline cache: {base_cache}", flush=True)

    norm = lambda t: "" if pd.isna(t) else normalizer(str(t)).strip()
    df["baseline_prediction"] = preds
    df["base_n"] = df["baseline_prediction"].apply(norm)
    df["err_base"], df["nref"] = E.count_errors(df["ref_norm"], df["base_n"])

    # 2. LoRA fold models
    order = np.random.RandomState(SEED).permutation(len(df))
    assigned = np.empty(len(df), dtype=int)
    assigned[order] = np.arange(len(df)) % len(avail)

    df["err_lora_sum"] = 0.0
    df["lora_words_sum"] = 0.0
    df["lora_empty_sum"] = 0.0
    df["lora_long_sum"] = 0.0
    df["n_models"] = 0
    df["lora_prediction"] = ""
    has_rep_pred = np.zeros(len(df), dtype=bool)
    fold_wers = []

    for j, k in enumerate(avail):
        idx = np.arange(len(df)) if a.all_folds else np.where(assigned == j)[0]
        if len(idx) == 0:
            continue
        d = df.iloc[idx]
        mode_tag = "all" if a.all_folds else f"oneeach{j}of{len(avail)}"
        p = os.path.join(OUT_DIR, "cache", f"lora_fold{k}_{mode_tag}_{tag}.csv")
        preds = E.load_cached(p, d, "lora_prediction")
        if preds is not None:
            print(f"[Step {j + 2}/{len(avail) + 1}] Loaded {len(preds):,} cached predictions for LoRA fold {k}", flush=True)
        else:
            print(f"\n[Step {j + 2}/{len(avail) + 1}] Loading & merging LoRA fold {k} onto {DEVICE}...", flush=True)
            m = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base", torch_dtype=DTYPE)
            m = PeftModel.from_pretrained(m, os.path.join(CV_DIR, f"fold{k}_final")).merge_and_unload().to(DEVICE)
            preds = run_batched_inference(m, processor, d["file_path"].tolist(), f"LoRA fold{k}")
            del m
            torch.cuda.empty_cache()
            pd.DataFrame({"file_path": d["file_path"], "lora_prediction": preds}).to_csv(p, index=False)
            print(f"  Saved fold {k} cache: {p}", flush=True)

        preds_n = [norm(x) for x in preds]
        e, _ = E.count_errors(d["ref_norm"], preds_n)
        word_counts = np.array([len(x.split()) for x in preds_n], dtype=float)
        empty_flags = np.array([1.0 if x == "" else 0.0 for x in preds_n])
        long_flags = (word_counts / np.maximum(d["nref"].values, 1) > 3).astype(float)

        df.loc[df.index[idx], "err_lora_sum"] += e
        df.loc[df.index[idx], "lora_words_sum"] += word_counts
        df.loc[df.index[idx], "lora_empty_sum"] += empty_flags
        df.loc[df.index[idx], "lora_long_sum"] += long_flags
        df.loc[df.index[idx], "n_models"] += 1

        need_rep = ~has_rep_pred[idx]
        if need_rep.any():
            df.loc[df.index[idx[need_rep]], "lora_prediction"] = np.array(preds, dtype=object)[need_rep]
            has_rep_pred[idx[need_rep]] = True

        if a.all_folds:
            fold_wers.append(E.corpus_wer(e, d["nref"].values))

    df = df[df["n_models"] > 0].copy()
    df["err_lora"] = df["err_lora_sum"] / df["n_models"]
    df["lora_n"] = df["lora_prediction"].apply(norm)

    mode_text = f"all {len(avail)} fold models, LoRA = their mean" if a.all_folds else \
        f"each clip scored by one of {len(avail)} cross-validated LoRA models"
    df.to_csv(os.path.join(OUT_DIR, "spire_all_predictions.csv"), index=False)
    print("\nComputing final metrics and generating charts...", flush=True)
    analyze(df, gcols, mode_text, fold_wers, OUT_DIR)
    print(f"\nAll outputs saved in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()