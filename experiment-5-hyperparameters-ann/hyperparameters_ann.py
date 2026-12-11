"""
Experiment 5: Effect of hidden layers and hyperparameters on ANN performance
Dataset   : Breast Cancer Wisconsin (binary: malignant / benign)

Concepts  : number of hidden layers, neurons, learning rate, batch size, epochs, dropout.
Method    : train several ANN configurations on the same split, compare accuracy and
            loss curves, and label each as underfitting / good fit / overfitting.

Run: python hyperparameters_ann.py --epochs 100 --out results
"""
import argparse
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from nn import MLP, standardize, loss_value

# name -> (hidden layer sizes, learning rate, batch size, dropout)
CONFIGS = {
    "A baseline (1x16)":          dict(hidden=[16],          lr=0.001, batch=32,  dropout=0.0),
    "B no hidden layer":          dict(hidden=[],            lr=0.001, batch=32,  dropout=0.0),
    "C deeper (3x32)":            dict(hidden=[32, 32, 32],  lr=0.001, batch=32,  dropout=0.0),
    "D wide (1x256)":             dict(hidden=[256],         lr=0.001, batch=32,  dropout=0.0),
    "E tiny lr (1e-5)":           dict(hidden=[16],          lr=1e-5,  batch=32,  dropout=0.0),
    "F large lr (0.5)":           dict(hidden=[16],          lr=0.5,   batch=32,  dropout=0.0),
    "G big batch (full)":         dict(hidden=[16],          lr=0.001, batch=-1,  dropout=0.0),
    "H small batch (4)":          dict(hidden=[16],          lr=0.001, batch=4,   dropout=0.0),
    "I big model, no dropout":    dict(hidden=[128, 128],    lr=0.003, batch=16,  dropout=0.0),
    "J big model + dropout 0.5":  dict(hidden=[128, 128],    lr=0.003, batch=16,  dropout=0.5),
}


def diagnose(h):
    """Rule-of-thumb diagnosis from the final training / validation numbers.

    underfitting : still poor on the TRAINING data (train accuracy < 93% or train loss > 0.25)
    overfitting  : validation loss is more than 0.08 above training loss (large generalisation
                   gap) OR training accuracy beats validation accuracy by more than 3 points
    good fit     : otherwise
    (These are heuristics for this small dataset; always confirm by looking at the curves.)
    """
    tr, va = h["acc"][-1], h["val_acc"][-1]
    if tr < 0.93 or h["loss"][-1] > 0.25:
        return "underfitting"
    if (h["val_loss"][-1] - h["loss"][-1]) > 0.08 or (tr - va) > 0.03:
        return "overfitting"
    return "good fit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = load_breast_cancer()
    X, y = d.data, d.target.astype(float).reshape(-1, 1)
    print(f"Dataset: Breast Cancer Wisconsin | {X.shape[0]} samples, {X.shape[1]} features")

    # small training set on purpose, so overfitting is visible
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.6, random_state=args.seed, stratify=y)
    Xval, Xte, yval, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=args.seed, stratify=ytmp)
    Xtr, Xval, Xte = standardize(Xtr, Xval, Xte)
    print(f"Split: train={len(Xtr)} val={len(Xval)} test={len(Xte)}\n")

    results, histories = [], {}
    for name, c in CONFIGS.items():
        sizes = [X.shape[1]] + c["hidden"] + [1]
        net = MLP(sizes, hidden="relu", output="sigmoid", loss="bce",
                  dropout=c["dropout"], seed=args.seed)
        batch = len(Xtr) if c["batch"] == -1 else c["batch"]
        h = net.fit(Xtr, ytr, Xval, yval, epochs=args.epochs, batch=batch, lr=c["lr"],
                    verbose=False, seed=args.seed)
        test_acc = float((net.predict(Xte) == yte[:, 0]).mean())
        diag = diagnose(h)
        histories[name] = h
        results.append(dict(config=name, layers=len(c["hidden"]), arch="-".join(map(str, sizes)),
                            lr=c["lr"], batch=batch, dropout=c["dropout"],
                            train_acc=h["acc"][-1], val_acc=h["val_acc"][-1], test_acc=test_acc,
                            train_loss=h["loss"][-1], val_loss=h["val_loss"][-1],
                            best_val_loss=min(h["val_loss"]), best_epoch=int(np.argmin(h["val_loss"])) + 1,
                            diagnosis=diag))
        print(f"{name:27s} train={h['acc'][-1]:.3f} val={h['val_acc'][-1]:.3f} test={test_acc:.3f} "
              f"| loss {h['loss'][-1]:.3f}/{h['val_loss'][-1]:.3f} (best val {min(h['val_loss']):.3f} @ep{int(np.argmin(h['val_loss']))+1}) -> {diag}")

    # ---- epochs study: same baseline model, different training length ----
    print("\nEffect of number of epochs (config A):")
    ep_rows = []
    for ep in (5, 20, 50, 100, 300):
        net = MLP([X.shape[1], 16, 1], output="sigmoid", loss="bce", seed=args.seed)
        h = net.fit(Xtr, ytr, Xval, yval, epochs=ep, batch=32, lr=0.001, verbose=False, seed=args.seed)
        ep_rows.append((ep, h["acc"][-1], h["val_acc"][-1], h["loss"][-1], h["val_loss"][-1]))
        print(f"  epochs={ep:3d}  train_acc={h['acc'][-1]:.3f}  val_acc={h['val_acc'][-1]:.3f}  "
              f"train_loss={h['loss'][-1]:.3f}  val_loss={h['val_loss'][-1]:.3f}")

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader(); w.writerows(results)

    # ---- graphs ----
    names = list(CONFIGS)
    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharey="row")
    for ax, n in zip(axes[0], names[:5]):
        h = histories[n]
        ax.plot(h["loss"], label="train"); ax.plot(h["val_loss"], label="val")
        ax.set_title(n, fontsize=9); ax.set_xlabel("epoch")
    for ax, n in zip(axes[1], names[5:]):
        h = histories[n]
        ax.plot(h["loss"], label="train"); ax.plot(h["val_loss"], label="val")
        ax.set_title(n, fontsize=9); ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("loss"); axes[1][0].set_ylabel("loss"); axes[0][0].legend()
    fig.suptitle("Loss curves per configuration (train vs validation)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "loss_curves.png"), dpi=110); plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharey=True)
    for ax, n in zip(axes.ravel(), names):
        h = histories[n]
        ax.plot(h["acc"], label="train"); ax.plot(h["val_acc"], label="val")
        ax.set_title(n, fontsize=9); ax.set_xlabel("epoch"); ax.set_ylim(0.3, 1.01)
    axes[0][0].set_ylabel("accuracy"); axes[1][0].set_ylabel("accuracy"); axes[0][0].legend()
    fig.suptitle("Accuracy curves per configuration (train vs validation)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "accuracy_curves.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names)); wd = 0.27
    ax.bar(x - wd, [r["train_acc"] for r in results], wd, label="train")
    ax.bar(x, [r["val_acc"] for r in results], wd, label="validation")
    ax.bar(x + wd, [r["test_acc"] for r in results], wd, label="test")
    ax.set_xticks(x); ax.set_xticklabels([n.split(" ", 1)[0] for n in names])
    ax.set_ylim(0.5, 1.02); ax.set_ylabel("accuracy"); ax.legend()
    ax.set_title("Accuracy by configuration (letters match the table)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "accuracy_comparison.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
