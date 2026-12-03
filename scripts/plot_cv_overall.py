r"""
Two-bar overall WER charts (Whisper-Base vs LoRA) from the cross-validation results.
Run:  python scripts/plot_cv_overall.py
Reads  cv_whisper_lora\results\cv_all_predictions.csv  and saves three PNGs next to it:
  cv_overall_wer_all.png      (Svarah + IITM pooled)
  cv_overall_wer_svarah.png   (Svarah only)
  cv_overall_wer_iitm.png     (IITM only)
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.environ.get("ASR_BASE_DIR", ".")
RES_DIR = os.path.join(BASE_DIR, "cv_whisper_lora", "results")
BASE_C, LORA_C = "#2a78d6", "#eb6834"


def corpus_wer(errs, nref):
    return 100.0 * errs.sum() / nref.sum()


def plot_two_bars(base, lora, title, out):
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(["Whisper-Base\n(Zero-Shot)", "Whisper-LoRA\n(Fine-Tuned, 5-fold CV)"], [base, lora],
                  color=[BASE_C, LORA_C], width=0.7)
    top = (int(max(base, lora) / 5) + 2) * 5
    ax.set_ylim(0, top)
    ax.set_ylabel("Word Error Rate (WER) %", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", color="#d0d0d0", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for b, v in zip(bars, (base, lora)):
        ax.text(b.get_x() + b.get_width() / 2, v + top * 0.015, "{:.2f}%".format(v), ha="center",
                fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Saved", out)


def main():
    df = pd.read_csv(os.path.join(RES_DIR, "cv_all_predictions.csv"))
    for tag, d, name in (("all", df, "Svarah + IITM"),
                         ("svarah", df[df["dataset"] == "svarah"], "Svarah"),
                         ("iitm", df[df["dataset"] == "iitm"], "IITM")):
        b, l = corpus_wer(d["err_base"], d["nref"]), corpus_wer(d["err_lora"], d["nref"])
        print("{:<14} n={:<6} base {:.2f}%  LoRA {:.2f}%".format(name, len(d), b, l))
        plot_two_bars(b, l, "Overall ASR Performance on {} ({:,} clips, out-of-fold)".format(name, len(d)),
                      os.path.join(RES_DIR, "cv_overall_wer_{}.png".format(tag)))


if __name__ == "__main__":
    main()