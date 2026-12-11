"""
Experiment 4: Multiclass flower classification (Iris) using an ANN.

Concepts: multiclass classification, one-hot encoding, softmax output,
          categorical cross-entropy, Adam optimizer.
Model   : Input(4) -> Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(3, Softmax)

Run: python iris_ann.py --epochs 200 --out results
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from nn import MLP, one_hot, standardize, confusion_matrix, gradient_check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    e = gradient_check("relu", "softmax", "cce")
    print(f"Gradient check (backprop vs numerical): {e:.2e} ({'OK' if e < 1e-6 else 'FAIL'})")

    data = load_iris()
    X, y, names = data.data, data.target, [str(n) for n in data.target_names]
    print(f"Dataset: Iris | {X.shape[0]} samples, {X.shape[1]} features, classes={names}")

    # 70% train / 15% validation / 15% test, stratified
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    Xval, Xte, yval, yte = train_test_split(Xtmp, ytmp, test_size=0.50, random_state=42, stratify=ytmp)
    Xtr, Xval, Xte = standardize(Xtr, Xval, Xte)          # scale using training statistics only
    Ytr, Yval = one_hot(ytr, 3), one_hot(yval, 3)          # one-hot encoding
    print(f"Split: train={len(Xtr)} val={len(Xval)} test={len(Xte)}")
    print("Example one-hot label:", ytr[0], "->", Ytr[0])

    net = MLP([4, 16, 8, 3], hidden="relu", output="softmax", loss="cce", seed=0)
    hist = net.fit(Xtr, Ytr, Xval, Yval, epochs=args.epochs, batch=args.batch, lr=args.lr)

    pred = net.predict(Xte)
    acc = float((pred == yte).mean())
    cm = confusion_matrix(yte, pred, 3)
    print(f"\nTEST ACCURACY: {acc * 100:.2f}%  ({(pred == yte).sum()}/{len(yte)} correct)")
    print("Confusion matrix (rows = true, cols = predicted):")
    print(cm)
    print("\nPer-class accuracy:")
    for c, n in enumerate(names):
        print(f"  {n:11s}: {cm[c, c] / cm[c].sum() * 100:.1f}%  ({cm[c].sum()} samples)")

    print("\nFirst 10 test predictions:")
    P = net.predict_proba(Xte)
    for i in range(10):
        print(f"  true={names[yte[i]]:10s} predicted={names[pred[i]]:10s} "
              f"confidence={P[i].max():.2f} {'OK' if pred[i] == yte[i] else 'WRONG'}")

    # ---- graphs ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["loss"], label="train"); ax[0].plot(hist["val_loss"], label="validation")
    ax[0].set_title("Categorical cross-entropy loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["acc"], label="train"); ax[1].plot(hist["val_acc"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "training_curves.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(names, rotation=20)
    ax.set_yticks(range(3)); ax.set_yticklabels(names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix (acc {acc*100:.2f}%)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "confusion_matrix.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
