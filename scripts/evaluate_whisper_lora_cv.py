"""
Evaluates the 5-fold cross-validated LoRA models against zero-shot Whisper-Base on ALL clips.

Every clip is scored once, by the model of the fold it belongs to (that model never trained on the clip's
speaker group / recording id). Baseline and LoRA use identical decoding and the same Whisper English normalizer.

    python scripts\\evaluate_whisper_lora_cv.py

It works with however many folds are trained so far (e.g. only fold0), so you can test the pipeline early.
Predictions are cached; re-running only does the missing work. Set MAX_IITM_PER_FOLD to a number (e.g. 2000)
to score only a random subset of IITM clips per fold if time is short (Svarah is always scored in full).
Outputs go to  <BASE_DIR>\\cv_whisper_lora\\results\\ .
"""
import os
import re
import sys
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

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("ASR_BASE_DIR", ".")
CV_DIR = os.path.join(BASE_DIR, "cv_whisper_lora")
FOLDS_CSV = os.path.join(CV_DIR, "cv_folds.csv")
RES_DIR = os.path.join(CV_DIR, "results")
N_FOLDS = 5
MAX_IITM_PER_FOLD = None          # None = score every IITM clip
BATCH_SIZE = 16                   # drop to 8 on CUDA out-of-memory
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
SEED = 42


# ==========================================
# 1. INFERENCE (same decoding for both models)
# ==========================================
def _clip_duration(path):
    try:
        return float(librosa.get_duration(path=path))
    except TypeError:
        return float(librosa.get_duration(filename=path))
    except Exception:
        return 0.0


def run_batched_inference(model, processor, file_paths, desc):
    n = len(file_paths)
    durations = [_clip_duration(p) for p in file_paths]
    order = np.argsort(durations)
    predictions = [""] * n
    model.eval()
    for i in tqdm(range(0, n, BATCH_SIZE), desc=desc):
        idx = order[i: i + BATCH_SIZE]
        audio, kept = [], []
        for j in idx:
            try:
                y, _ = librosa.load(file_paths[j], sr=16000)
                audio.append(y)
                kept.append(j)
            except Exception:
                pass
        if not audio:
            continue
        max_dur = min(max(len(y) for y in audio) / 16000, 30.0)
        feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(DEVICE, dtype=DTYPE)
        with torch.no_grad():
            ids = model.generate(feats, language="english", task="transcribe",
                                 max_new_tokens=min(225, int(max_dur * 7) + 10), no_repeat_ngram_size=4)
        for j, text in zip(kept, processor.batch_decode(ids, skip_special_tokens=True)):
            predictions[j] = text.strip()
    return predictions


def load_cached(path, df, col):
    if os.path.exists(path):
        prev = pd.read_csv(path)
        if len(prev) == len(df) and (prev["file_path"].astype(str).values == df["file_path"].astype(str).values).all() \
                and col in prev.columns:
            return prev[col].fillna("").astype(str).tolist()
    return None


# ==========================================
# 2. METRICS (pure functions)
# ==========================================
def edit_distance(ref, hyp):
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def count_errors(refs, preds):
    errs, nref = [], []
    for r, p in zip(refs, preds):
        rw, pw = r.split(), p.split()
        errs.append(edit_distance(rw, pw))
        nref.append(len(rw))
    return np.array(errs), np.array(nref)


def corpus_wer(errs, nref):
    errs, nref = np.asarray(errs), np.asarray(nref)
    tot = nref.sum()
    return float(errs.sum() / tot) if tot > 0 else float("nan")


def paired_bootstrap(df, group_col, n_boot=2000, seed=0):
    """95% interval of (baseline WER - LoRA WER) in points, resampling whole groups."""
    g = df.groupby(group_col).agg(eb=("err_base", "sum"), el=("err_lora", "sum"), nr=("nref", "sum"))
    eb, el, nr = g["eb"].values, g["el"].values, g["nr"].values
    k = len(g)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, k, k)
        tot = nr[idx].sum()
        if tot > 0:
            diffs.append((eb[idx].sum() - el[idx].sum()) / tot)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return lo * 100, hi * 100, float((np.array(diffs) > 0).mean()), k


def wer_pair(d):
    return corpus_wer(d["err_base"], d["nref"]), corpus_wer(d["err_lora"], d["nref"])


def by_language_table(df):
    rows = []
    for lang, g in df[df["dataset"] == "svarah"].groupby("primary_language"):
        b, l = wer_pair(g)
        rows.append({"primary_language": lang, "clips": len(g), "ref_words": int(g["nref"].sum()),
                     "baseline_wer": b, "lora_wer": l, "change_points": (l - b) * 100})
    t = pd.DataFrame(rows).sort_values("baseline_wer", ascending=False).reset_index(drop=True)
    return t


# ==========================================
# 3. CHART
# ==========================================
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BASE_C, LORA_C = "#2a78d6", "#eb6834"      # categorical slots 1 and 2 of the validated reference palette


def make_language_chart(lang_tab, svarah_pair, iitm_pair, n_sv, n_iitm, folds_done, out_path):
    """Horizontal grouped bars: Whisper-Base vs LoRA, one row per native language (+ two summary rows)."""
    rows = []   # (label, sublabel, base, lora)
    rows.append(("All Svarah", "{:,} clips".format(n_sv), svarah_pair[0], svarah_pair[1]))
    if iitm_pair is not None:
        rows.append(("IITM (all speakers)", "{:,} clips".format(n_iitm), iitm_pair[0], iitm_pair[1]))
    n_summary = len(rows)
    for _, r in lang_tab.iterrows():
        rows.append((str(r["primary_language"]).title(), "n={:,}".format(int(r["clips"])),
                     r["baseline_wer"], r["lora_wer"]))

    vals = [v * 100 for r in rows for v in (r[2], r[3]) if not np.isnan(v)]
    vmax = max(vals)
    step = 10 if vmax > 40 else 5 if vmax > 15 else 2
    vtop = step * int(np.ceil(vmax / step))

    W = 1180
    PITCH, BAR_H, BAR_GAP = 34, 11, 2
    TOP, SEP = 150, 22
    plot_h = PITCH * len(rows) + SEP
    H = TOP + plot_h + 100
    X0, X1 = 250, 830
    xv = lambda v: X0 + (v / vtop) * (X1 - X0)

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    px = lambda s: s * 0.72
    F = {"family": "DejaVu Sans"}

    def text(x, y, s, size, color, weight="normal", ha="left"):
        ax.text(x, y, s, fontsize=px(size), color=color, fontweight=weight, ha=ha, va="baseline", **F)

    def right_bar(x0, x1, y0, y1, r, color):
        if x1 - x0 <= 2 * r:
            ax.add_patch(Rectangle((x0, y0), max(x1 - x0, 1), y1 - y0, facecolor=color, edgecolor="none"))
            return
        v = [(x0, y0), (x1 - r, y0), (x1, y0), (x1, y0 + r), (x1, y1 - r), (x1, y1), (x1 - r, y1), (x0, y1), (x0, y0)]
        c = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(v, c), facecolor=color, edgecolor="none", lw=0))

    text(40, 46, "Whisper-Base vs LoRA: word error rate by native language", 22, INK, "bold")
    text(40, 70, "Corpus WER (%), lower is better. {}-fold cross-validation: every clip is scored by a model that never trained "
                 "on its speaker group.".format(folds_done), 12.5, INK2)
    lx = 40
    for label, color in (("Whisper-Base zero-shot", BASE_C), ("LoRA fine-tuned (cross-validated)", LORA_C)):
        ax.add_patch(Rectangle((lx, 92), 12, 12, facecolor=color, edgecolor="none"))
        text(lx + 19, 103, label, 12.5, INK2)
        lx += 19 + len(label) * 7.2 + 30
    text(X1 + 30, TOP - 12, "Base \u2192 LoRA  (change, pts)", 11, MUTED)

    # vertical grid + ticks
    y_bottom = TOP + plot_h
    for t in range(0, int(vtop) + 1, step):
        x = xv(t)
        if t > 0:
            ax.plot([x, x], [TOP - 6, y_bottom], color=GRID, lw=0.72, solid_capstyle="butt", zorder=0)
        text(x, y_bottom + 22, str(t), 11, MUTED, ha="center")
    ax.plot([X0, X0], [TOP - 6, y_bottom], color=BASELINE, lw=0.72, solid_capstyle="butt", zorder=1)
    text((X0 + X1) / 2, y_bottom + 46, "Corpus WER (%)", 11.5, INK2, ha="center")

    y = TOP
    for i, (label, sub, b, l) in enumerate(rows):
        if i == n_summary and n_summary:
            ax.plot([40, W - 40], [y + SEP / 2 - 4] * 2, color=GRID, lw=0.72, zorder=0)
            y += SEP
        yc = y + PITCH / 2
        top = yc - (BAR_H * 2 + BAR_GAP) / 2
        weight = "bold" if i < n_summary else "normal"
        text(X0 - 14, yc - 1, label, 12.5, INK, weight, ha="right")
        text(X0 - 14, yc + 12, sub, 10, MUTED, ha="right")
        if not np.isnan(b):
            right_bar(X0, xv(b * 100), top, top + BAR_H, 4, BASE_C)
        if not np.isnan(l):
            right_bar(X0, xv(l * 100), top + BAR_H + BAR_GAP, top + 2 * BAR_H + BAR_GAP, 4, LORA_C)
        d = (l - b) * 100
        text(X1 + 30, yc + 4, "{:.1f} \u2192 {:.1f}   ({}{:.1f})".format(b * 100, l * 100, "\u2212" if d < 0 else "+", abs(d)),
             12, INK, weight)
        y += PITCH

    text(40, H - 34, "Languages with few clips are noisy; n is shown under each name. Svarah has no speaker id: a group is "
                     "language | state | gender.", 10, MUTED)
    text(40, H - 18, "IITM has no native-language label, so it is one row. Svarah prompts repeat across speakers, so some test "
                     "sentences were seen in training (split reported in cv_summary.txt).", 10, MUTED)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ==========================================
# 4. ANALYSIS (pure, takes the merged out-of-fold table)
# ==========================================
def analyze(df, folds_done, res_dir):
    os.makedirs(res_dir, exist_ok=True)
    lines = []
    P = lambda s="": (print(s), lines.append(s))

    sv, ii = df[df["dataset"] == "svarah"], df[df["dataset"] == "iitm"]
    P("=" * 64)
    P("OUT-OF-FOLD RESULTS ({} of {} folds evaluated; {:,} clips scored once each)".format(folds_done, N_FOLDS, len(df)))
    P("=" * 64)
    pairs = {}
    for name, d in (("Svarah", sv), ("IITM", ii), ("All clips pooled", df)):
        if len(d):
            b, l = wer_pair(d)
            pairs[name] = (b, l)
            P("{:<18} n={:<6} Whisper-Base {:6.2f}% | LoRA {:6.2f}% | change {:+.2f} pts (negative = LoRA better)".format(
                name, len(d), b * 100, l * 100, (l - b) * 100))
            if name != "All clips pooled":
                gcol = "group"
                if d[gcol].nunique() >= 5:
                    lo, hi, pb, k = paired_bootstrap(d, gcol)
                    P("{:<18} 95% interval of the IMPROVEMENT (baseline minus LoRA; bootstrap over {} groups): [{:+.2f}, {:+.2f}] pts; LoRA better in {:.0f}% of resamples".format(
                        "", k, lo, hi, pb * 100))

    tab = by_language_table(df)
    tab.to_csv(os.path.join(res_dir, "cv_wer_by_language.csv"), index=False)
    if len(tab):
        P("")
        P("Average over Svarah languages (each language counts equally): Whisper-Base {:.2f}% | LoRA {:.2f}%".format(
            tab["baseline_wer"].mean() * 100, tab["lora_wer"].mean() * 100))
        P("Languages where LoRA is lower: {} of {}".format(int((tab["lora_wer"] < tab["baseline_wer"]).sum()), len(tab)))

    # seen / unseen sentences (Svarah prompts repeat across speakers)
    if len(sv) and "seen" in sv.columns:
        P("")
        P("Svarah split by whether the sentence was in that fold's training text:")
        for label, m in (("sentence seen in training", sv["seen"]), ("sentence NEVER seen", ~sv["seen"])):
            if m.sum():
                b, l = wer_pair(sv[m])
                P("  {:<27} n={:<5} Whisper-Base {:6.2f}% | LoRA {:6.2f}%".format(label, int(m.sum()), b * 100, l * 100))

    # fold-by-fold consistency
    rows = []
    for (ds, k), g in df.groupby(["dataset", "fold"]):
        b, l = wer_pair(g)
        rows.append({"dataset": ds, "fold": int(k), "clips": len(g), "baseline_wer": b, "lora_wer": l})
    pd.DataFrame(rows).to_csv(os.path.join(res_dir, "cv_wer_by_fold.csv"), index=False)
    P("")
    P("Per-fold WER (consistency check):")
    P(pd.DataFrame(rows).assign(baseline_wer=lambda d: (d.baseline_wer * 100).round(2),
                                lora_wer=lambda d: (d.lora_wer * 100).round(2)).to_string(index=False))

    # diagnostics
    rw = max(int(df["nref"].sum()), 1)
    P("")
    P("Prediction length / reference length (1.0 ideal): baseline {:.2f} | LoRA {:.2f}".format(
        df["base_n"].str.split().str.len().sum() / rw, df["lora_n"].str.split().str.len().sum() / rw))

    chart = os.path.join(res_dir, "cv_wer_by_language_chart.png")
    if len(sv):
        make_language_chart(tab, pairs["Svarah"], pairs.get("IITM"), len(sv), len(ii), folds_done, chart)
        P("Chart saved: {}".format(chart))
    with open(os.path.join(res_dir, "cv_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return tab


# ==========================================
# 5. MAIN
# ==========================================
def collect_predictions(folds, processor, normalizer):
    avail = [k for k in range(N_FOLDS) if os.path.isdir(os.path.join(CV_DIR, "fold{}_final".format(k)))]
    if not avail:
        sys.exit("No trained fold models found in {}. Run finetune_whisper_lora_cv.py first.".format(CV_DIR))
    print("Trained folds found: {}".format(avail))

    per_fold = {}
    for k in avail:
        d = folds[folds["fold"] == k]
        if MAX_IITM_PER_FOLD:
            ii = d[d["dataset"] == "iitm"]
            if len(ii) > MAX_IITM_PER_FOLD:
                ii = ii.sample(n=MAX_IITM_PER_FOLD, random_state=SEED)
            d = pd.concat([d[d["dataset"] == "svarah"], ii])
        per_fold[k] = d.sort_values("file_path").reset_index(drop=True)

    cache = os.path.join(RES_DIR, "cache")
    os.makedirs(cache, exist_ok=True)

    # zero-shot baseline for all selected clips (loaded once)
    base_model = None
    for k, d in per_fold.items():
        p = os.path.join(cache, "baseline_fold{}.csv".format(k))
        preds = load_cached(p, d, "baseline_prediction")
        if preds is None:
            if base_model is None:
                print("Loading zero-shot Whisper-Base...")
                base_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base", torch_dtype=DTYPE).to(DEVICE)
            preds = run_batched_inference(base_model, processor, d["file_path"].tolist(), "Baseline fold{}".format(k))
            pd.DataFrame({"file_path": d["file_path"], "baseline_prediction": preds}).to_csv(p, index=False)
        d["baseline_prediction"] = preds
    if base_model is not None:
        del base_model
        torch.cuda.empty_cache()

    # each fold's LoRA model scores that fold's clips
    for k, d in per_fold.items():
        p = os.path.join(cache, "lora_fold{}.csv".format(k))
        preds = load_cached(p, d, "lora_prediction")
        if preds is None:
            print("Loading LoRA model of fold {}...".format(k))
            base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base", torch_dtype=DTYPE)
            lora = PeftModel.from_pretrained(base, os.path.join(CV_DIR, "fold{}_final".format(k))).merge_and_unload().to(DEVICE)
            preds = run_batched_inference(lora, processor, d["file_path"].tolist(), "LoRA fold{}".format(k))
            del lora
            torch.cuda.empty_cache()
            pd.DataFrame({"file_path": d["file_path"], "lora_prediction": preds}).to_csv(p, index=False)
        d["lora_prediction"] = preds

        tt = os.path.join(CV_DIR, "train_texts_fold{}.csv".format(k))
        texts = set(pd.read_csv(tt)["text"].dropna().astype(str)) if os.path.exists(tt) else set()
        d["seen"] = d["ref_norm"].isin(texts)

    df = pd.concat(per_fold.values(), ignore_index=True)
    norm = lambda t: "" if pd.isna(t) else normalizer(str(t)).strip()
    df["base_n"] = df["baseline_prediction"].apply(norm)
    df["lora_n"] = df["lora_prediction"].apply(norm)
    df["err_base"], df["nref"] = count_errors(df["ref_norm"], df["base_n"])
    df["err_lora"], _ = count_errors(df["ref_norm"], df["lora_n"])
    return df, len(avail)


def main():
    print("Device: {} | Precision: {}".format(DEVICE, DTYPE))
    if not os.path.exists(FOLDS_CSV):
        sys.exit("{} not found. Run finetune_whisper_lora_cv.py first.".format(FOLDS_CSV))
    os.makedirs(RES_DIR, exist_ok=True)
    folds = pd.read_csv(FOLDS_CSV)
    processor = WhisperProcessor.from_pretrained("openai/whisper-base", language="english", task="transcribe")
    normalizer = EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)

    df, folds_done = collect_predictions(folds, processor, normalizer)
    out = os.path.join(RES_DIR, "cv_all_predictions.csv")
    df.to_csv(out, index=False)
    print("Saved {}".format(out))
    analyze(df, folds_done, RES_DIR)


if __name__ == "__main__":
    main()