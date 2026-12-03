import os
import sys
import warnings
import torch
import librosa
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from peft import PeftModel

warnings.filterwarnings("ignore")

# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_DIR = os.environ.get("ASR_BASE_DIR", ".")

# Which fine-tuned model to evaluate. Change the folder name for another model, or pass it on the
# command line:  python evaluate_whisper_lora.py whisper_lora_v3_final
LORA_MODEL_DIR = os.path.join(BASE_DIR, "whisper_lora_v2_final")
if len(sys.argv) > 1:
    LORA_MODEL_DIR = sys.argv[1] if os.path.isabs(sys.argv[1]) else os.path.join(BASE_DIR, sys.argv[1])
MODEL_TAG = os.path.basename(os.path.normpath(LORA_MODEL_DIR))
DECODE_TAG = "nr4"  # part of the cache file names; change it if you change the decoding settings below

# Test sets. Both are held out from training (Svarah by speaker group, IITM by recording/text, in v3).
# Needs columns: file_path, cleaned_transcript (and primary_language for the per-language chart).
EVAL_SETS = {
    "svarah": {"csv": os.path.join(BASE_DIR, "svarah_test_unseen.csv"), "max_samples": None},
    "iitm_heldout": {"csv": os.path.join(BASE_DIR, "iitm_test_heldout.csv"), "max_samples": None},  # made by v3 training
}
# Written by the v3 training script: every sentence the model trained on. Used to split the test
# results into "sentence seen in training" and "sentence never seen" (speakers are unseen either way).
TRAIN_TEXTS_CSV = os.path.join(BASE_DIR, "train_texts_v3.csv")

BATCH_SIZE = 16  # drop to 8 if you get CUDA out-of-memory
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ==========================================
# 2. HELPERS
# ==========================================
def resolve_audio_path(path):
    clean_p = str(path).replace("\\", "/")
    if os.path.isabs(clean_p) and os.path.exists(clean_p):
        return clean_p
    candidate = os.path.join(BASE_DIR, *clean_p.lstrip("./").split("/"))
    return candidate if os.path.exists(candidate) else path


def _clip_duration(path):
    try:
        return float(librosa.get_duration(path=path))
    except TypeError:
        return float(librosa.get_duration(filename=path))
    except Exception:
        return 0.0


def run_batched_inference(model, processor, file_paths, desc):
    """Batches clips of similar length together and caps the number of generated tokens by clip
    duration, so short clips cannot turn into long looping outputs. The SAME decoding settings are
    used for the baseline and the fine-tuned model."""
    n = len(file_paths)
    durations = [_clip_duration(p) for p in file_paths]
    order = np.argsort(durations)
    predictions = [""] * n
    long_clips = int(sum(d > 30 for d in durations))
    model.eval()

    for i in tqdm(range(0, n, BATCH_SIZE), desc=desc):
        idx = order[i: i + BATCH_SIZE]
        audio_arrays, kept = [], []
        for j in idx:
            try:
                y, _ = librosa.load(file_paths[j], sr=16000)
                audio_arrays.append(y)
                kept.append(j)
            except Exception:
                pass
        if not audio_arrays:
            continue

        max_dur = min(max(len(y) for y in audio_arrays) / 16000, 30.0)
        inputs = processor(
            audio_arrays, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(DEVICE, dtype=DTYPE)

        with torch.no_grad():
            pred_ids = model.generate(
                inputs,
                language="english",
                task="transcribe",
                max_new_tokens=min(225, int(max_dur * 7) + 10),
                no_repeat_ngram_size=4,
            )
        decoded = processor.batch_decode(pred_ids, skip_special_tokens=True)
        for j, text in zip(kept, decoded):
            predictions[j] = text.strip()

    if long_clips:
        print("  Note: {} clips are longer than 30 s and were truncated by Whisper.".format(long_clips))
    return predictions


def edit_distance(ref, hyp):
    """Word-level Levenshtein distance (substitutions + deletions + insertions)."""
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
    """Standard corpus-level WER: total errors / total reference words (rows with empty reference skipped)."""
    mask = nref > 0
    tot = nref[mask].sum()
    return float(errs[mask].sum() / tot) if tot > 0 else float("nan")


def paired_bootstrap(df, group_col, n_boot=2000, seed=0):
    """Resample whole speaker groups to see whether the baseline-vs-LoRA gap is larger than noise."""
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
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return lo * 100, hi * 100, float((diffs > 0).mean()), k


def load_cached(path, df, col):
    if os.path.exists(path):
        prev = pd.read_csv(path)
        same = len(prev) == len(df) and (prev["file_path"].astype(str).values == df["file_path"].astype(str).values).all()
        if same and col in prev.columns:
            return prev[col].fillna("").astype(str).tolist()
    return None


# ==========================================
# 3. EVALUATE ONE SET
# ==========================================
def evaluate_set(name, cfg, processor, normalizer, train_texts):
    print("\n" + "#" * 60)
    print("Evaluating set: {}   |   model: {}".format(name, MODEL_TAG))
    print("#" * 60)

    if not os.path.exists(cfg["csv"]):
        print("  Skipping: {} not found.".format(cfg["csv"]))
        return None

    df = pd.read_csv(cfg["csv"])
    if cfg["max_samples"] and len(df) > cfg["max_samples"]:
        df = df.sample(n=cfg["max_samples"], random_state=42).reset_index(drop=True)
    print("  {} utterances".format(len(df)))
    paths = df["file_path"].apply(resolve_audio_path).tolist()

    base_cache = os.path.join(BASE_DIR, "eval_{}_baseline_{}.csv".format(name, DECODE_TAG))
    lora_cache = os.path.join(BASE_DIR, "eval_{}_{}_{}.csv".format(name, MODEL_TAG, DECODE_TAG))

    base_preds = load_cached(base_cache, df, "baseline_prediction")
    if base_preds is None:
        print("  Loading zero-shot Whisper-Base...")
        base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base", torch_dtype=DTYPE).to(DEVICE)
        base_preds = run_batched_inference(base, processor, paths, "Baseline")
        del base
        torch.cuda.empty_cache()
        pd.DataFrame({"file_path": df["file_path"], "baseline_prediction": base_preds}).to_csv(base_cache, index=False)

    lora_preds = load_cached(lora_cache, df, "lora_prediction")
    if lora_preds is None:
        print("  Loading LoRA model from {} ...".format(LORA_MODEL_DIR))
        base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base", torch_dtype=DTYPE)
        lora = PeftModel.from_pretrained(base, LORA_MODEL_DIR).merge_and_unload().to(DEVICE)
        lora_preds = run_batched_inference(lora, processor, paths, "LoRA")
        del lora
        torch.cuda.empty_cache()
        pd.DataFrame({"file_path": df["file_path"], "lora_prediction": lora_preds}).to_csv(lora_cache, index=False)

    df["baseline_prediction"] = base_preds
    df["lora_prediction"] = lora_preds

    # Same normalizer for references and both models
    norm = lambda t: "" if pd.isna(t) else normalizer(str(t)).strip()
    df["ref_n"] = df["cleaned_transcript"].apply(norm)
    df["base_n"] = df["baseline_prediction"].apply(norm)
    df["lora_n"] = df["lora_prediction"].apply(norm)

    df["err_base"], df["nref"] = count_errors(df["ref_n"], df["base_n"])
    df["err_lora"], _ = count_errors(df["ref_n"], df["lora_n"])

    base_wer = corpus_wer(df["err_base"].values, df["nref"].values)
    lora_wer = corpus_wer(df["err_lora"].values, df["nref"].values)

    print("\n  CORPUS WER (Whisper normalizer) on {}".format(name))
    print("    Whisper-Base zero-shot : {:.2f}%".format(base_wer * 100))
    print("    LoRA fine-tuned        : {:.2f}%".format(lora_wer * 100))
    print("    Absolute change        : {:+.2f} points (positive = LoRA better)".format((base_wer - lora_wer) * 100))

    # Is the gap bigger than noise? (resamples whole speaker groups)
    group_col = next((c for c in ("speaker_group", "primary_language") if c in df.columns), None)
    if group_col and df[group_col].nunique() >= 5:
        lo, hi, p_better, k = paired_bootstrap(df, group_col)
        print("    95% interval of the gain (bootstrap over {} {} groups): [{:+.2f}, {:+.2f}] points; "
              "LoRA better in {:.0f}% of resamples".format(k, group_col, lo, hi, p_better * 100))

    # Split by whether the sentence was in the training text
    if train_texts is not None:
        seen = df["ref_n"].isin(train_texts)
        for label, m in (("sentence seen in training", seen), ("sentence NEVER seen", ~seen)):
            if m.sum() > 0:
                b = corpus_wer(df.loc[m, "err_base"].values, df.loc[m, "nref"].values)
                l = corpus_wer(df.loc[m, "err_lora"].values, df.loc[m, "nref"].values)
                print("    {:<27}: n={:<5} baseline {:.2f}% | LoRA {:.2f}%".format(label, int(m.sum()), b * 100, l * 100))

    # Diagnostics
    rw = df["ref_n"].str.split().str.len().sum()
    print("  Prediction length / reference length (1.0 ideal; >>1 = loops, <1 = truncation)")
    print("    baseline: {:.2f} | LoRA: {:.2f}".format(df["base_n"].str.split().str.len().sum() / max(rw, 1),
                                                       df["lora_n"].str.split().str.len().sum() / max(rw, 1)))
    print("  Empty predictions: baseline {} | LoRA {}".format((df["base_n"] == "").sum(), (df["lora_n"] == "").sum()))
    ratio = lambda p: p.str.split().str.len() / df["nref"].clip(lower=1)
    print("  Outputs more than 3x longer than the reference: baseline {} | LoRA {}".format(
        int((ratio(df["base_n"]) > 3).sum()), int((ratio(df["lora_n"]) > 3).sum())))

    # Worst regressions for manual inspection
    df["base_row_wer"] = df["err_base"] / df["nref"].clip(lower=1)
    df["lora_row_wer"] = df["err_lora"] / df["nref"].clip(lower=1)
    df["delta"] = df["lora_row_wer"] - df["base_row_wer"]
    worst = df.sort_values("delta", ascending=False).head(15)
    worst_path = os.path.join(BASE_DIR, "worst_cases_{}_{}.csv".format(name, MODEL_TAG))
    worst[["file_path", "ref_n", "base_n", "lora_n", "base_row_wer", "lora_row_wer"]].to_csv(worst_path, index=False)
    print("  Saved {}".format(worst_path))

    df.to_csv(os.path.join(BASE_DIR, "eval_{}_{}_full.csv".format(name, MODEL_TAG)), index=False)

    # Native-language breakdown
    if "primary_language" in df.columns:
        rows = []
        for lang, g in df.groupby("primary_language"):
            rows.append({
                "primary_language": lang,
                "n": len(g),
                "baseline_wer": corpus_wer(g["err_base"].values, g["nref"].values),
                "lora_wer": corpus_wer(g["err_lora"].values, g["nref"].values),
            })
        summary = pd.DataFrame(rows).sort_values("baseline_wer", ascending=False).reset_index(drop=True)
        summary.to_csv(os.path.join(BASE_DIR, "wer_by_language_{}_{}.csv".format(name, MODEL_TAG)), index=False)
        make_chart(summary, base_wer, lora_wer, name, len(df))

    return {"set": name, "n": len(df), "baseline_wer": base_wer, "lora_wer": lora_wer}


def make_chart(summary, base_overall, lora_overall, name, n):
    plot_df = pd.concat([
        summary[["primary_language", "baseline_wer", "lora_wer"]],
        pd.DataFrame([{"primary_language": "OVERALL", "baseline_wer": base_overall, "lora_wer": lora_overall}]),
    ], ignore_index=True)

    melted = plot_df.melt(id_vars="primary_language", var_name="Model", value_name="WER")
    melted["WER"] = melted["WER"] * 100
    melted["Model"] = melted["Model"].replace({
        "baseline_wer": "Whisper-Base zero-shot (overall {:.1f}%)".format(base_overall * 100),
        "lora_wer": "LoRA fine-tuned (overall {:.1f}%)".format(lora_overall * 100),
    })

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(16, 7))
    sns.barplot(data=melted, x="primary_language", y="WER", hue="Model", palette=["#5c81c1", "#db8e5c"], ax=ax)
    ax.axvline(x=len(plot_df) - 1.5, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_title("WER by native language ({}, N={:,}, model {})".format(name, n, MODEL_TAG), fontsize=15, fontweight="bold")
    ax.set_xlabel("Native language background")
    ax.set_ylabel("Corpus WER (%) - lower is better")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f", fontsize=7, padding=2)
    ax.legend(title=None, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    fig.tight_layout()
    out = os.path.join(BASE_DIR, "wer_chart_{}_{}.png".format(name, MODEL_TAG))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  Chart saved to {}".format(out))


# ==========================================
# 4. MAIN
# ==========================================
def main():
    print("Device: {} | Precision: {} | Model: {}".format(DEVICE, DTYPE, LORA_MODEL_DIR))
    if not os.path.isdir(LORA_MODEL_DIR):
        sys.exit("LoRA folder not found: {}".format(LORA_MODEL_DIR))
    processor = WhisperProcessor.from_pretrained("openai/whisper-base", language="english", task="transcribe")
    normalizer = EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)

    train_texts = None
    if os.path.exists(TRAIN_TEXTS_CSV):
        train_texts = set(pd.read_csv(TRAIN_TEXTS_CSV)["text"].dropna().astype(str))
        print("Loaded {} training sentences for the seen/unseen split.".format(len(train_texts)))

    results = []
    for name, cfg in EVAL_SETS.items():
        r = evaluate_set(name, cfg, processor, normalizer, train_texts)
        if r:
            results.append(r)

    if results:
        print("\n" + "=" * 60)
        print(pd.DataFrame(results).assign(
            baseline_wer=lambda d: (d.baseline_wer * 100).round(2),
            lora_wer=lambda d: (d.lora_wer * 100).round(2),
        ).to_string(index=False))
        print("=" * 60)


if __name__ == "__main__":
    main()