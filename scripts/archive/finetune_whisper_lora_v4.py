import os
import re
import sys
import math
import torch
import numpy as np
import pandas as pd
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
# 1. CONFIGURATION (RTX 4050 6GB, Windows)
# ==========================================
BASE_DIR = os.environ.get("ASR_BASE_DIR", ".")
SVARAH_CSV = os.path.join(BASE_DIR, "processed_svarah_dataset", "processed_metadata.csv")
IITM_CSV = os.path.join(BASE_DIR, "processed_iitm_dataset", "processed_metadata.csv")

# The Svarah split files written by v2. v3 REUSES them so the unseen test set stays exactly the same,
# which keeps v2 and v3 results comparable.
SVARAH_TRAIN_CSV = os.path.join(BASE_DIR, "svarah_train_v2.csv")
SVARAH_VAL_CSV = os.path.join(BASE_DIR, "svarah_val_v2.csv")
SVARAH_TEST_CSV = os.path.join(BASE_DIR, "svarah_test_unseen.csv")

# New in v3
IITM_HELDOUT_CSV = os.path.join(BASE_DIR, "iitm_test_heldout_10k.csv")  # large in-domain test set (never trained on)
TRAIN_TEXTS_CSV = os.path.join(BASE_DIR, "train_texts_v4.csv")       # sentences used in training (for the evaluator)
OUTPUT_DIR = os.path.join(BASE_DIR, "whisper_lora_v4_checkpoints")
FINAL_MODEL_DIR = os.path.join(BASE_DIR, "whisper_lora_v4_final")

# ---- training recipe ----
NUM_EPOCHS = 3
BATCH_SIZE = 8            # drop to 4 if you hit CUDA out-of-memory
GRAD_ACCUM = 4            # effective batch size 32
LEARNING_RATE = 2e-4
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.1
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]  # attention + MLP layers

# ---- data mix: make the training data look like the test domain ----
IITM_MIX_SAMPLES = 2500   # v2 used 8000, which drowned out the Svarah-style speech
MAX_REPEATS_IITM = 2      # one news sentence at most this many times
SVARAH_REPEAT = 2         # each Svarah training clip appears this many times per epoch (with different augmentation)
IITM_HELDOUT_N = 10000    # IITM clips kept out of training entirely (v3 used 500)
# Svarah reuses the same prompts (words, sentences) across speakers. Removing training clips whose text
# also appears in the test set would delete most short-word clips, so by default we KEEP them. The evaluator
# then reports WER separately for "sentence seen in training" and "sentence never seen" test clips.
# Set True for a strictly text-disjoint (harder, more conservative) setup.
REMOVE_TEST_TEXT_OVERLAP = False
IITM_GROUP_REGEX = r"^[^_]+_eng_(\d+)_"   # guess: the number after "_eng_" is a speaker/recording id (unverified)

AUGMENT = True            # light speed perturbation + noise on training audio only
SEED = 42
MAX_VAL_UTTERANCES = 500

USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
USE_FP16 = torch.cuda.is_available() and not USE_BF16
IS_V5 = version.parse(transformers.__version__) >= version.parse("5.0.0")
WARMUP_KWARGS = {"warmup_steps": 0.1} if IS_V5 else {"warmup_ratio": 0.1}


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


def read_existing(csv_path):
    df = pd.read_csv(csv_path)
    df["file_path"] = df["file_path"].apply(resolve_path)
    return df[df["file_path"].apply(os.path.exists)].reset_index(drop=True)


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


def get_gid(p):
    m = re.search(IITM_GROUP_REGEX, str(p).replace("\\", "/").split("/")[-1])
    return m.group(1) if m else None


def make_iitm_pools(normalizer):
    """Returns (iitm_train_pool, iitm_heldout). The held-out set is created once, saved, and reused."""
    iitm_df = read_existing(IITM_CSV)
    iitm_df["norm"] = iitm_df["cleaned_transcript"].apply(
        lambda t: "" if pd.isna(t) else normalizer(str(t)).strip())
    iitm_df = iitm_df[iitm_df["norm"] != ""].drop_duplicates(subset="file_path").reset_index(drop=True)
    print("IITM: {} usable clips.".format(len(iitm_df)))

    if os.path.exists(IITM_HELDOUT_CSV):
        held = pd.read_csv(IITM_HELDOUT_CSV)
        held["file_path"] = held["file_path"].apply(resolve_path)
        print("Reusing existing held-out IITM test set ({} clips).".format(len(held)))
    else:
        rng = np.random.RandomState(SEED)
        gid = iitm_df["file_path"].apply(get_gid)
        match_rate = gid.notna().mean()
        if match_rate >= 0.9:
            iitm_df["gid"] = gid
            groups = sorted(iitm_df["gid"].dropna().unique().tolist())
            rng.shuffle(groups)
            chosen, count = set(), 0
            sizes = iitm_df["gid"].value_counts()
            for g in groups:
                if count >= IITM_HELDOUT_N:
                    break
                chosen.add(g)
                count += int(sizes[g])
            held = iitm_df[iitm_df["gid"].isin(chosen)]
            print("Held-out IITM split by filename id ({:.0%} of names matched; unverified that the id is a "
                  "speaker): {} ids, {} clips.".format(match_rate, len(chosen), len(held)))
        else:
            held = iitm_df.sample(n=min(IITM_HELDOUT_N, len(iitm_df)), random_state=SEED)
            print("Filenames do not match the id pattern; held-out IITM set is a random sample "
                  "(not speaker-disjoint) - say so in the paper.")
        held[["file_path", "cleaned_transcript"]].to_csv(IITM_HELDOUT_CSV, index=False)
        print("Saved {}".format(IITM_HELDOUT_CSV))

    held_texts = {normalizer(str(t)).strip() for t in held["cleaned_transcript"].dropna()}
    held_paths = set(held["file_path"].astype(str))
    pool = iitm_df[~iitm_df["file_path"].astype(str).isin(held_paths) & ~iitm_df["norm"].isin(held_texts)]
    held_ids = set(g for g in held["file_path"].apply(get_gid) if g is not None)
    n_before = len(pool)
    pool = pool[~pool["file_path"].apply(get_gid).isin(held_ids)]   # no recording id appears in both train and test
    print("Removed {} more pool clips that share a recording id with the held-out set.".format(n_before - len(pool)))
    pool = pool.groupby("norm").head(MAX_REPEATS_IITM)
    print("IITM training pool after removing held-out clips/sentences and repeats: {} clips.".format(len(pool)))
    return pool.reset_index(drop=True), held


def build_training_frames(normalizer):
    for p in (SVARAH_TRAIN_CSV, SVARAH_VAL_CSV, SVARAH_TEST_CSV):
        if not os.path.exists(p):
            sys.exit("Missing {}.\nRun finetune_whisper_lora_v2.py once first: it creates the Svarah "
                     "train/val/test split files that v3 reuses.".format(p))

    sv_train = read_existing(SVARAH_TRAIN_CSV)[["file_path", "cleaned_transcript"]]
    sv_val = read_existing(SVARAH_VAL_CSV)[["file_path", "cleaned_transcript"]]
    sv_test = read_existing(SVARAH_TEST_CSV)
    for d in (sv_train, sv_val):
        d["norm"] = d["cleaned_transcript"].apply(lambda t: "" if pd.isna(t) else normalizer(str(t)).strip())
    sv_train = sv_train[sv_train["norm"] != ""].drop_duplicates(subset="file_path")
    sv_val = sv_val[sv_val["norm"] != ""].drop_duplicates(subset="file_path")
    test_texts = {normalizer(str(t)).strip() for t in sv_test["cleaned_transcript"].dropna()}

    if REMOVE_TEST_TEXT_OVERLAP:
        n0 = len(sv_train)
        sv_train = sv_train[~sv_train["norm"].isin(test_texts)]
        sv_val = sv_val[~sv_val["norm"].isin(test_texts)]
        print("Removed Svarah train clips whose text is in the test set: {} -> {}".format(n0, len(sv_train)))
    else:
        share = sv_train["norm"].isin(test_texts).mean()
        print("{:.0%} of Svarah training clips have text that also appears in the (speaker-disjoint) test set. "
              "The evaluator reports seen/unseen sentences separately.".format(share))

    iitm_pool, _ = make_iitm_pools(normalizer)
    if IITM_MIX_SAMPLES > 0 and len(iitm_pool) > IITM_MIX_SAMPLES:
        iitm_pool = iitm_pool.sample(n=IITM_MIX_SAMPLES, random_state=SEED)

    train = pd.concat([
        pd.concat([sv_train[["file_path", "norm"]]] * SVARAH_REPEAT, ignore_index=True),
        iitm_pool[["file_path", "norm"]],
    ], ignore_index=True)
    train = train.rename(columns={"norm": "cleaned_transcript"}).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    if len(sv_val) > MAX_VAL_UTTERANCES:
        sv_val = sv_val.sample(n=MAX_VAL_UTTERANCES, random_state=SEED)
    val = sv_val[["file_path", "norm"]].rename(columns={"norm": "cleaned_transcript"}).reset_index(drop=True)

    n_sv = len(sv_train) * SVARAH_REPEAT
    print("Training mix: {} clips per epoch = {} Svarah (x{} repeats, {:.0%}) + {} IITM; validation: {} Svarah "
          "clips from other speakers.".format(len(train), n_sv, SVARAH_REPEAT, n_sv / len(train), len(iitm_pool), len(val)))

    pd.DataFrame({"text": sorted(set(train["cleaned_transcript"]))}).to_csv(TRAIN_TEXTS_CSV, index=False)
    return train, val


def main():
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU not found. Check your PyTorch CUDA installation.")
    print("GPU: {} | bf16={} fp16={}".format(torch.cuda.get_device_name(0), USE_BF16, USE_FP16))

    processor = WhisperProcessor.from_pretrained("openai/whisper-base", language="english", task="transcribe")
    tokenizer = processor.tokenizer
    normalizer = EnglishTextNormalizer(tokenizer.english_spelling_normalizer)

    train_df, val_df = build_training_frames(normalizer)

    train_ds = Dataset.from_pandas(train_df).cast_column("file_path", Audio(sampling_rate=16000))
    val_ds = Dataset.from_pandas(val_df).cast_column("file_path", Audio(sampling_rate=16000))

    aug_rng = np.random.RandomState(SEED)

    def augment(y):
        y = np.asarray(y, dtype=np.float32)
        if aug_rng.rand() < 0.5:                       # speed perturbation (+- 10%)
            f = aug_rng.uniform(0.9, 1.1)
            n = int(len(y) / f)
            if n > 200:
                y = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)
        if aug_rng.rand() < 0.3:                       # background noise, 15-30 dB SNR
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

    # ==========================================
    # 2. MODEL & LoRA SETUP
    # ==========================================
    print("Initializing Whisper-Base with LoRA (v4)...")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base")
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False
    # Generation settings used for validation WER; same as the evaluator
    model.generation_config.language = "english"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.no_repeat_ngram_size = 4
    decoder_start_token_id = model.config.decoder_start_token_id

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS,
                             lora_dropout=LORA_DROPOUT, bias="none")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor, decoder_start_token_id=decoder_start_token_id)

    def compute_metrics(pred):
        pred_ids = pred.predictions
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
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
    print("~{} steps per epoch, {} total; validating (loss + WER) every {} steps.".format(
        steps_per_epoch, steps_per_epoch * NUM_EPOCHS, eval_steps))

    # ==========================================
    # 3. TRAINING ARGUMENTS
    # ==========================================
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        fp16=USE_FP16,
        bf16=USE_BF16,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",        # pick the checkpoint with the lowest validation WER
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=25,
        report_to=["none"],
        remove_unused_columns=False,
        label_names=["labels"],
        **WARMUP_KWARGS,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting LoRA v4 fine-tuning (LR={}, epochs={}, r={})...".format(LEARNING_RATE, NUM_EPOCHS, LORA_R))
    trainer.train()

    model.save_pretrained(FINAL_MODEL_DIR)
    processor.save_pretrained(FINAL_MODEL_DIR)
    print("Done! Best (lowest validation WER) LoRA v4 model saved to: {}".format(FINAL_MODEL_DIR))
    print("Evaluate it with:  python evaluate_whisper_lora.py whisper_lora_v4_final")


if __name__ == "__main__":
    main()