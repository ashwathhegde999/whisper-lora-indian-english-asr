"""
5-fold cross-validated LoRA fine-tuning of Whisper-Base on ALL your data (Svarah + IITM).

WHY CROSS-VALIDATION: a model must never be scored on clips it trained on, otherwise the WER is meaningless.
So the data is cut into 5 folds. For fold k we train on the other 4 folds and test on fold k. After 5 runs
EVERY clip has been tested exactly once, by a model that never saw that clip's speaker group / recording id.

  - Svarah: no speaker id exists, so a "group" = primary_language | native_place_state | gender (same proxy as before).
  - IITM  : group = the number after "_eng_" in the file name (recording id; unverified that it is a speaker).
  - Groups are never split across folds. IITM sentences that appear in a fold's test part are removed from that
    fold's training data. Svarah prompts repeat across speakers, so they are NOT removed; the evaluator reports
    WER for "sentence seen in training" and "never seen" separately.
  - Checkpoint selection uses a validation set made of whole Svarah groups taken from the TRAINING folds only.

USAGE (from your scripts folder, with the GPU environment active):
    python scripts\\finetune_whisper_lora_cv.py                 # trains all 5 folds, skips finished folds (resumable)
    python scripts\\finetune_whisper_lora_cv.py --fold 2        # only fold 2
    python scripts\\finetune_whisper_lora_cv.py --final         # OPTIONAL: one model trained on all data (cannot be evaluated fairly)
    python scripts\\finetune_whisper_lora_cv.py --force         # retrain folds even if they exist
Then run evaluate_whisper_lora_cv.py.
"""
import os
import re
import sys
import math
import argparse
import subprocess
import numpy as np
import pandas as pd
import torch
import transformers
from packaging import version
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import Dataset, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from peft import LoraConfig, get_peft_model

# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_DIR = os.environ.get("ASR_BASE_DIR", ".")
SVARAH_CSV = os.path.join(BASE_DIR, "processed_svarah_dataset", "processed_metadata.csv")
IITM_CSV = os.path.join(BASE_DIR, "processed_iitm_dataset", "processed_metadata.csv")

CV_DIR = os.path.join(BASE_DIR, "cv_whisper_lora")          # everything from this script lives here
FOLDS_CSV = os.path.join(CV_DIR, "cv_folds.csv")             # which clip is in which fold (the evaluator reads it)
N_FOLDS = 5

# ---- training recipe: identical to v4 (the one that worked) ----
NUM_EPOCHS = 3
BATCH_SIZE = 8            # drop to 4 if you hit CUDA out-of-memory
GRAD_ACCUM = 4            # effective batch size 32
LEARNING_RATE = 2e-4
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.1
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]

IITM_MIX_SAMPLES = 2500   # IITM clips per training run. Raising it (e.g. 6000) trains longer and pulls the model
                          # towards IITM news speech; the proven v4 value is 2500.
MAX_REPEATS_IITM = 2      # one IITM sentence at most this many times in the pool
SVARAH_REPEAT = 2         # each Svarah training clip appears this many times per epoch (different augmentation)
VAL_FRACTION = 0.10       # share of the training-fold Svarah clips (whole groups) used for checkpoint selection
MAX_VAL_UTTERANCES = 500
AUGMENT = True
SEED = 42
IITM_GROUP_REGEX = r"^[^_]+_eng_(\d+)_"

USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
USE_FP16 = torch.cuda.is_available() and not USE_BF16
IS_V5 = version.parse(transformers.__version__) >= version.parse("5.0.0")
WARMUP_KWARGS = {"warmup_steps": 0.1} if IS_V5 else {"warmup_ratio": 0.1}


# ==========================================
# 2. HELPERS
# ==========================================
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch["attention_mask"].ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def resolve_path(path):
    clean_p = str(path).replace("\\", "/")
    if os.path.isabs(clean_p) and os.path.exists(clean_p):
        return clean_p
    candidate = os.path.join(BASE_DIR, *clean_p.lstrip("./").split("/"))
    return candidate if os.path.exists(candidate) else clean_p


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


def assign_groups_to_folds(group_sizes, n_folds, seed):
    """group_sizes: dict group -> number of clips. Whole groups go to one fold; greedy balancing so every
    fold ends up with about the same number of clips. Deterministic for a given seed."""
    rng = np.random.RandomState(seed)
    groups = sorted(group_sizes)
    rng.shuffle(groups)                                           # random tie-break
    groups.sort(key=lambda g: -group_sizes[g])                    # stable: biggest groups first
    load = [0] * n_folds
    out = {}
    for g in groups:
        k = int(np.argmin(load))
        out[g] = k
        load[k] += group_sizes[g]
    return out


def build_folds(normalizer):
    """Creates (or reuses) cv_folds.csv covering ALL usable clips of both datasets."""
    if os.path.exists(FOLDS_CSV):
        folds = pd.read_csv(FOLDS_CSV)
        print("Reusing {} ({} clips, {} folds).".format(FOLDS_CSV, len(folds), folds["fold"].nunique()))
        return folds

    parts = []
    # ---- Svarah ----
    sv = pd.read_csv(SVARAH_CSV)
    sv["file_path"] = sv["file_path"].apply(resolve_path)
    sv = sv[sv["file_path"].apply(os.path.exists)].drop_duplicates(subset="file_path").copy()
    for c in ("primary_language", "native_place_state", "gender"):
        sv[c] = sv[c].fillna("unknown").astype(str).str.strip().str.lower()
    sv["group"] = "sv|" + sv["primary_language"] + "|" + sv["native_place_state"] + "|" + sv["gender"]
    sv["dataset"] = "svarah"
    parts.append(sv[["dataset", "file_path", "cleaned_transcript", "group", "primary_language", "gender"]])

    # ---- IITM ----
    iit = pd.read_csv(IITM_CSV)
    iit["file_path"] = iit["file_path"].apply(resolve_path)
    iit = iit[iit["file_path"].apply(os.path.exists)].drop_duplicates(subset="file_path").copy()
    base = iit["file_path"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-1]
    gid = base.str.extract(IITM_GROUP_REGEX)[0]
    print("IITM file names matching the id pattern: {:.1%}".format(gid.notna().mean()))
    iit["group"] = np.where(gid.notna(), "iitm|" + gid.fillna(""), "iitm_file|" + base)
    iit["dataset"] = "iitm"
    iit["primary_language"] = "IITM"
    iit["gender"] = ""
    parts.append(iit[["dataset", "file_path", "cleaned_transcript", "group", "primary_language", "gender"]])

    df = pd.concat(parts, ignore_index=True)
    df["ref_norm"] = df["cleaned_transcript"].apply(lambda t: "" if pd.isna(t) else normalizer(str(t)).strip())
    df = df[df["ref_norm"] != ""].reset_index(drop=True)

    df["fold"] = -1
    for ds in ("svarah", "iitm"):                       # folds are balanced separately inside each dataset
        m = df["dataset"] == ds
        sizes = df.loc[m, "group"].value_counts().to_dict()
        fmap = assign_groups_to_folds(sizes, N_FOLDS, SEED)
        df.loc[m, "fold"] = df.loc[m, "group"].map(fmap)

    os.makedirs(CV_DIR, exist_ok=True)
    df.to_csv(FOLDS_CSV, index=False)
    print("Saved {}".format(FOLDS_CSV))
    print(df.groupby(["dataset", "fold"]).agg(clips=("file_path", "size"), groups=("group", "nunique")).to_string())
    return df


def split_for_fold(folds, fold):
    """Returns (train_frame, val_frame, train_texts). fold=-1 means 'train on everything' (no test part)."""
    test = folds[folds["fold"] == fold]
    rest = folds[folds["fold"] != fold]

    # ---- Svarah: whole groups -> validation, the rest -> training ----
    sv = rest[rest["dataset"] == "svarah"]
    rng = np.random.RandomState(SEED + fold + 1)
    groups = sorted(sv["group"].unique())
    rng.shuffle(groups)
    sizes = sv["group"].value_counts()
    val_groups, n_val = [], 0
    for g in groups:
        if n_val >= VAL_FRACTION * len(sv):
            break
        val_groups.append(g)
        n_val += int(sizes[g])
    sv_val = sv[sv["group"].isin(val_groups)]
    sv_train = sv[~sv["group"].isin(val_groups)]
    if len(sv_val) > MAX_VAL_UTTERANCES:
        sv_val = sv_val.sample(n=MAX_VAL_UTTERANCES, random_state=SEED)

    # ---- IITM: no sentence that is in this fold's IITM test part ----
    iit = rest[rest["dataset"] == "iitm"]
    test_texts = set(test.loc[test["dataset"] == "iitm", "ref_norm"])
    iit = iit[~iit["ref_norm"].isin(test_texts)]
    iit = iit.groupby("ref_norm").head(MAX_REPEATS_IITM)
    if IITM_MIX_SAMPLES > 0 and len(iit) > IITM_MIX_SAMPLES:
        iit = iit.sample(n=IITM_MIX_SAMPLES, random_state=SEED + fold + 1)

    train = pd.concat([pd.concat([sv_train[["file_path", "ref_norm"]]] * SVARAH_REPEAT, ignore_index=True),
                       iit[["file_path", "ref_norm"]]], ignore_index=True)
    train = train.rename(columns={"ref_norm": "cleaned_transcript"}).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    val = sv_val[["file_path", "ref_norm"]].rename(columns={"ref_norm": "cleaned_transcript"}).reset_index(drop=True)

    n_sv = len(sv_train) * SVARAH_REPEAT
    print("Fold {}: train {} clips/epoch = {} Svarah (x{}) + {} IITM | validation {} Svarah clips from {} unseen groups"
          " | test (not touched) {} clips".format(fold, len(train), n_sv, SVARAH_REPEAT, len(iit), len(val),
                                                  len(val_groups), len(test)))
    return train, val, sorted(set(train["cleaned_transcript"]))


# ==========================================
# 3. TRAIN ONE FOLD (runs inside its own process)
# ==========================================
def train_fold(fold):
    import math
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU not found. Check your PyTorch CUDA installation.")
    tag = "all_data" if fold < 0 else "fold{}".format(fold)
    out_ckpt = os.path.join(CV_DIR, tag + "_checkpoints")
    out_final = os.path.join(CV_DIR, tag + "_final")
    print("=" * 60 + "\nTraining {} | GPU: {} | bf16={} fp16={}\n".format(
        tag, torch.cuda.get_device_name(0), USE_BF16, USE_FP16) + "=" * 60)

    processor = WhisperProcessor.from_pretrained("openai/whisper-base", language="english", task="transcribe")
    tokenizer = processor.tokenizer
    normalizer = EnglishTextNormalizer(tokenizer.english_spelling_normalizer)

    folds = build_folds(normalizer)
    train_df, val_df, train_texts = split_for_fold(folds, fold)
    pd.DataFrame({"text": train_texts}).to_csv(os.path.join(CV_DIR, "train_texts_{}.csv".format(tag)), index=False)

    train_ds = Dataset.from_pandas(train_df).cast_column("file_path", Audio(sampling_rate=16000))
    val_ds = Dataset.from_pandas(val_df).cast_column("file_path", Audio(sampling_rate=16000))
    aug_rng = np.random.RandomState(SEED + fold + 1)

    def augment(y):
        y = np.asarray(y, dtype=np.float32)
        if aug_rng.rand() < 0.5:
            f = aug_rng.uniform(0.9, 1.1)
            n = int(len(y) / f)
            if n > 200:
                y = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)
        if aug_rng.rand() < 0.3:
            snr = aug_rng.uniform(15, 30)
            power = float(np.mean(y ** 2)) + 1e-10
            y = y + (aug_rng.randn(len(y)) * math.sqrt(power / (10 ** (snr / 10)))).astype(np.float32)
        return y

    def make_transform(train):
        def prepare(batch):
            feats = []
            for a in batch["file_path"]:
                y = augment(a["array"]) if (train and AUGMENT) else a["array"]
                feats.append(processor.feature_extractor(y, sampling_rate=a["sampling_rate"]).input_features[0])
            labels = [tokenizer(str(t), truncation=True, max_length=448).input_ids for t in batch["cleaned_transcript"]]
            return {"input_features": feats, "labels": labels}
        return prepare

    train_ds.set_transform(make_transform(True))
    val_ds.set_transform(make_transform(False))

    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base")
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    model.generation_config.language = "english"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.no_repeat_ngram_size = 4
    decoder_start_token_id = model.config.decoder_start_token_id
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS,
                                             lora_dropout=LORA_DROPOUT, bias="none"))
    model.print_trainable_parameters()

    collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor, decoder_start_token_id=decoder_start_token_id)

    def compute_metrics(pred):
        pred_ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        pred_ids = np.where(pred_ids == -100, tokenizer.pad_token_id, pred_ids)
        label_ids = np.where(pred.label_ids == -100, tokenizer.pad_token_id, pred.label_ids)
        preds = [normalizer(s).strip() for s in tokenizer.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [normalizer(s).strip() for s in tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
        errs = words = 0
        for r, p in zip(refs, preds):
            rw = r.split()
            if rw:
                errs += edit_distance(rw, p.split())
                words += len(rw)
        return {"wer": errs / max(words, 1)}

    steps_per_epoch = math.ceil(len(train_df) / (BATCH_SIZE * GRAD_ACCUM))
    eval_steps = max(10, steps_per_epoch // 2)
    print("~{} steps/epoch, {} total; validating every {} steps.".format(steps_per_epoch, steps_per_epoch * NUM_EPOCHS, eval_steps))

    args = Seq2SeqTrainingArguments(
        output_dir=out_ckpt, num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM, learning_rate=LEARNING_RATE, weight_decay=0.01,
        max_grad_norm=1.0, lr_scheduler_type="cosine", gradient_checkpointing=True,
        fp16=USE_FP16, bf16=USE_BF16, dataloader_num_workers=0, dataloader_pin_memory=True,
        eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps,
        save_total_limit=3, load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
        predict_with_generate=True, generation_max_length=225, logging_steps=25, report_to=["none"],
        remove_unused_columns=False, label_names=["labels"], seed=SEED, **WARMUP_KWARGS)

    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                             data_collator=collator, compute_metrics=compute_metrics)
    trainer.train()
    model.save_pretrained(out_final)
    processor.save_pretrained(out_final)
    print("Saved best-validation model: {}".format(out_final))


# ==========================================
# 4. ORCHESTRATOR
# ==========================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None, help="train only this fold (0..{})".format(N_FOLDS - 1))
    ap.add_argument("--final", action="store_true", help="also/only train one model on ALL data")
    ap.add_argument("--force", action="store_true", help="retrain even if the fold's model exists")
    a = ap.parse_args()

    if a.fold is not None:                                   # child process: train exactly one fold
        train_fold(a.fold)
        return

    os.makedirs(CV_DIR, exist_ok=True)
    if not os.path.exists(FOLDS_CSV):                        # create the fold file once, in the parent
        proc = WhisperProcessor.from_pretrained("openai/whisper-base", language="english", task="transcribe")
        build_folds(EnglishTextNormalizer(proc.tokenizer.english_spelling_normalizer))

    todo = [] if a.final else list(range(N_FOLDS))
    if a.final:
        todo = [-1]
    for k in todo:
        tag = "all_data" if k < 0 else "fold{}".format(k)
        if os.path.isdir(os.path.join(CV_DIR, tag + "_final")) and not a.force:
            print("{}: already trained, skipping (use --force to retrain).".format(tag))
            continue
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--fold", str(k)])   # one process per fold frees GPU memory
        if rc != 0:
            sys.exit("{} failed (exit code {}). Fix the error and re-run: finished folds are skipped.".format(tag, rc))
    print("\nAll requested training finished. Next:  python scripts\\evaluate_whisper_lora_cv.py")


if __name__ == "__main__":
    main()