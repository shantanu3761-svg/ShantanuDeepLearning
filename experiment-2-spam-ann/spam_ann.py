"""
Experiment 2: Spam / non-spam classification using an ANN (SMS Spam Collection).

Concepts: text preprocessing, feature extraction (TF-IDF), ANN classification,
          sigmoid output activation, binary cross-entropy.
Model   : Input(TF-IDF, 2000) -> Dense(64, ReLU) -> Dense(1, Sigmoid)
Output  : confusion matrix, precision, recall, F1 and accuracy.

Dataset (UCI "SMS Spam Collection", 5,574 messages). The script looks for it in this order:
  1. --data path          (the UCI file "SMSSpamCollection", or the Kaggle "spam.csv")
  2. ./SMSSpamCollection or ./spam.csv in the current folder
  3. automatic download from the UCI repository (needs internet)

Run: python spam_ann.py --epochs 30 --out results
     python spam_ann.py --demo        # tiny synthetic data, only to test that the code runs
"""
import argparse
import csv
import io
import os
import re
import urllib.request
import zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from nn import MLP, confusion_matrix, gradient_check

UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


# ---------------------------------------------------------------- data
def _read_uci_text(text):
    rows = [ln.split("\t", 1) for ln in text.splitlines() if "\t" in ln]
    return [r[1] for r in rows], [1 if r[0].strip() == "spam" else 0 for r in rows]


def load_sms(path=None):
    candidates = [p for p in [path, "SMSSpamCollection", "spam.csv"] if p]
    for p in candidates:
        if os.path.exists(p):
            if p.lower().endswith(".csv"):                       # Kaggle format: v1,v2,...
                with open(p, encoding="latin-1", newline="") as f:
                    rd = csv.reader(f); next(rd)
                    rows = [(r[0], r[1]) for r in rd if len(r) >= 2]
                return [r[1] for r in rows], [1 if r[0] == "spam" else 0 for r in rows], f"local file {p}"
            with open(p, encoding="utf-8", errors="replace") as f:
                t, l = _read_uci_text(f.read())
            return t, l, f"local file {p}"
    try:
        raw = urllib.request.urlopen(UCI_URL, timeout=30).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            t, l = _read_uci_text(z.read("SMSSpamCollection").decode("utf-8", "replace"))
        return t, l, "UCI repository (downloaded)"
    except Exception as e:
        raise SystemExit(
            "Could not find or download the SMS Spam Collection dataset.\n"
            "Download it from https://archive.ics.uci.edu/dataset/228/sms+spam+collection "
            "(or Kaggle 'SMS Spam Collection Dataset'), unzip it next to this script, and run again.\n"
            f"Details: {e}")


def demo_data(n=1200, seed=0):
    """Synthetic messages for a smoke test ONLY. Not real data; results are meaningless."""
    rng = np.random.default_rng(seed)
    spam_w = "free win prize claim cash urgent offer call now txt reward winner".split()
    ham_w = "hello see you later dinner home meeting ok thanks tomorrow lunch bus".split()
    common = "the a to and is at on in for me".split()
    texts, labels = [], []
    for _ in range(n):
        s = int(rng.random() < 0.15)
        pool = (spam_w if s else ham_w)
        words = list(rng.choice(pool, 5)) + list(rng.choice(common, 4)) + list(rng.choice(spam_w + ham_w, 2))
        rng.shuffle(words)
        texts.append(" ".join(words)); labels.append(s)
    return texts, labels, "DEMO synthetic data (NOT the real dataset)"


def clean(text):
    """Preprocessing: lower-case, mask URLs / numbers, strip punctuation, squeeze spaces."""
    t = text.lower()
    t = re.sub(r"http\S+|www\.\S+", " urltoken ", t)
    t = re.sub(r"\d+", " numtoken ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--features", type=int, default=2000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    e = gradient_check("relu", "sigmoid", "bce")
    print(f"Gradient check (backprop vs numerical): {e:.2e} ({'OK' if e < 1e-6 else 'FAIL'})")

    texts, labels, source = demo_data() if args.demo else load_sms(args.data)
    y = np.array(labels)
    print(f"Dataset: {source}\n  {len(texts)} messages | spam={y.sum()} ({y.mean()*100:.1f}%) | ham={(1-y).sum()}")
    print("  example ham :", texts[int(np.where(y == 0)[0][0])][:80])
    print("  example spam:", texts[int(np.where(y == 1)[0][0])][:80])

    # 1) preprocessing  2) split  3) feature extraction (TF-IDF fitted on TRAIN only)
    cleaned = [clean(t) for t in texts]
    Ttr, Ttmp, ytr, ytmp = train_test_split(cleaned, y, test_size=0.30, random_state=42, stratify=y)
    Tval, Tte, yval, yte = train_test_split(Ttmp, ytmp, test_size=0.50, random_state=42, stratify=ytmp)
    vec = TfidfVectorizer(max_features=args.features, stop_words="english", ngram_range=(1, 1))
    Xtr = vec.fit_transform(Ttr).toarray()
    Xval, Xte = vec.transform(Tval).toarray(), vec.transform(Tte).toarray()
    print(f"Features: TF-IDF with {Xtr.shape[1]} words | train={len(Xtr)} val={len(Xval)} test={len(Xte)}")

    net = MLP([Xtr.shape[1], 64, 1], hidden="relu", output="sigmoid", loss="bce", seed=0)
    hist = net.fit(Xtr, ytr.reshape(-1, 1).astype(float), Xval, yval.reshape(-1, 1).astype(float),
                   epochs=args.epochs, batch=args.batch, lr=args.lr)

    proba = net.predict_proba(Xte)[:, 0]
    pred = (proba >= 0.5).astype(int)
    cm = confusion_matrix(yte, pred, 2)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    acc = (tp + tn) / cm.sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print("\nTEST RESULTS (spam = positive class)")
    print(f"  Confusion matrix (rows=true, cols=predicted):  [[TN={tn} FP={fp}]\n"
          f"                                                  [FN={fn} TP={tp}]]")
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  Precision: {prec*100:.2f}%   (of messages flagged spam, how many really were)")
    print(f"  Recall   : {rec*100:.2f}%   (of real spam, how much was caught)")
    print(f"  F1-score : {f1*100:.2f}%")

    print("\nSample predictions:")
    for i in range(8):
        print(f"  [{'SPAM' if pred[i] else 'ham ':4s} p={proba[i]:.2f}] (true {'spam' if yte[i] else 'ham'}) {Tte[i][:60]}")

    # ---- graphs ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["loss"], label="train"); ax[0].plot(hist["val_loss"], label="validation")
    ax[0].set_title("Binary cross-entropy loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["acc"], label="train"); ax[1].plot(hist["val_acc"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "training_curves.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ham", "spam"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["ham", "spam"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix\nacc {acc*100:.1f}%  precision {prec*100:.1f}%  recall {rec*100:.1f}%", fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "confusion_matrix.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
