"""
ANN for handwritten digit recognition (0-9) -- NumPy only, manual backpropagation.

Architecture : Input (784) -> Dense(128, ReLU) -> Dense(64, ReLU) -> Dense(10, Softmax)
Loss         : Categorical cross-entropy
Optimizer    : Mini-batch gradient descent with Adam
Output       : test accuracy, confusion matrix, training curves, sample predictions

Usage:
    python mnist_ann.py                  # auto-load MNIST (keras -> openml -> ./mnist.npz)
    python mnist_ann.py --data mnist.npz # npz with x_train, y_train, x_test, y_test
    python mnist_ann.py --epochs 20
If MNIST cannot be loaded, scikit-learn's bundled 8x8 digits are used as a fallback.
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------------
def load_data(path=None):
    """Return (x_train, y_train, x_test, y_test, name, image_shape). Pixels in 0..255."""
    # a) local npz file
    for p in [path, "mnist.npz"]:
        if p and os.path.exists(p):
            d = np.load(p)
            return (d["x_train"], d["y_train"], d["x_test"], d["y_test"],
                    "MNIST (local npz)", (28, 28))
    # b) keras
    try:
        from tensorflow.keras.datasets import mnist
        (xt, yt), (xs, ys) = mnist.load_data()
        return xt, yt, xs, ys, "MNIST (keras)", (28, 28)
    except Exception:
        pass
    # c) openml via scikit-learn (standard 60k/10k split)
    try:
        from sklearn.datasets import fetch_openml
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        y = y.astype(int)
        return X[:60000], y[:60000], X[60000:], y[60000:], "MNIST (openml)", (28, 28)
    except Exception:
        pass
    # d) fallback: scikit-learn bundled 8x8 digits (1797 samples, pixels 0..16)
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    d = load_digits()
    X = d.data / 16.0 * 255.0
    xt, xs, yt, ys = train_test_split(X, d.target, test_size=0.2,
                                      random_state=42, stratify=d.target)
    return xt, yt, xs, ys, "sklearn 8x8 digits (MNIST fallback)", (8, 8)


def preprocess(x):
    return x.reshape(len(x), -1).astype(np.float64) / 255.0


def one_hot(y, k=10):
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1.0
    return out


# ----------------------------------------------------------------------------
# 2. Network
# ----------------------------------------------------------------------------
def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    return (z > 0).astype(z.dtype)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)          # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class ANN:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            self.W.append(rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in))  # He init
            self.b.append(np.zeros((1, n_out)))
        # Adam state
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    # ---- forward propagation ----
    def forward(self, X):
        self.Z, self.A = [], [X]
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            self.Z.append(z)
            a = softmax(z) if i == len(self.W) - 1 else relu(z)
            self.A.append(a)
        return a

    # ---- backpropagation ----
    def backward(self, Y):
        m = Y.shape[0]
        L = len(self.W)
        dW, db = [None] * L, [None] * L
        dz = (self.A[-1] - Y) / m                 # softmax + cross-entropy gradient
        for i in reversed(range(L)):
            dW[i] = self.A[i].T @ dz
            db[i] = dz.sum(axis=0, keepdims=True)
            if i > 0:
                dz = (dz @ self.W[i].T) * relu_grad(self.Z[i - 1])
        return dW, db

    def step(self, dW, db, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for i in range(len(self.W)):
            for p, g, m_, v_ in ((self.W, dW, self.mW, self.vW), (self.b, db, self.mb, self.vb)):
                m_[i] = b1 * m_[i] + (1 - b1) * g[i]
                v_[i] = b2 * v_[i] + (1 - b2) * g[i] ** 2
                mh = m_[i] / (1 - b1 ** self.t)
                vh = v_[i] / (1 - b2 ** self.t)
                p[i] -= lr * mh / (np.sqrt(vh) + eps)

    def predict(self, X):
        return self.forward(X).argmax(axis=1)


def cross_entropy(P, Y):
    return -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1))


# ----------------------------------------------------------------------------
# 3. Sanity check: analytic gradients vs numerical gradients
# ----------------------------------------------------------------------------
def gradient_check(seed=1):
    rng = np.random.default_rng(seed)
    net = ANN([6, 5, 4, 3], seed=seed)
    X = rng.standard_normal((8, 6))
    Y = one_hot(rng.integers(0, 3, 8), 3)
    net.forward(X)
    dW, _ = net.backward(Y)
    worst = 0.0
    h = 1e-5
    for li in range(len(net.W)):
        for _ in range(6):
            i = rng.integers(net.W[li].shape[0]); j = rng.integers(net.W[li].shape[1])
            old = net.W[li][i, j]
            net.W[li][i, j] = old + h; lp = cross_entropy(net.forward(X), Y)
            net.W[li][i, j] = old - h; lm = cross_entropy(net.forward(X), Y)
            net.W[li][i, j] = old
            num = (lp - lm) / (2 * h)
            ana = dW[li][i, j]
            worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    return worst


# ----------------------------------------------------------------------------
# 4. Training / evaluation
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    err = gradient_check()
    print(f"Gradient check max relative error: {err:.2e}  ({'OK' if err < 1e-6 else 'FAIL'})")

    xt, yt, xs, ys, name, shape = load_data(args.data)
    print(f"Dataset: {name} | train={len(xt)} test={len(xs)} | image={shape[0]}x{shape[1]}")
    Xtr, Xte = preprocess(xt), preprocess(xs)
    Ytr = one_hot(yt)

    # hold out 10% of training data for validation
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Xtr)); nval = len(Xtr) // 10
    vi, ti = idx[:nval], idx[nval:]
    Xval, yval = Xtr[vi], yt[vi]
    Xfit, Yfit, yfit = Xtr[ti], Ytr[ti], yt[ti]

    net = ANN([Xtr.shape[1], 128, 64, 10], seed=0)
    hist = {"loss": [], "train_acc": [], "val_acc": []}
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(len(Xfit))
        tot = 0.0
        for s in range(0, len(perm), args.batch):
            b = perm[s:s + args.batch]
            P = net.forward(Xfit[b])
            tot += cross_entropy(P, Yfit[b]) * len(b)
            dW, db = net.backward(Yfit[b])
            net.step(dW, db, args.lr)
        hist["loss"].append(tot / len(perm))
        hist["train_acc"].append((net.predict(Xfit) == yfit).mean())
        hist["val_acc"].append((net.predict(Xval) == yval).mean())
        print(f"Epoch {ep:2d}/{args.epochs}  loss={hist['loss'][-1]:.4f}  "
              f"train_acc={hist['train_acc'][-1]:.4f}  val_acc={hist['val_acc'][-1]:.4f}")

    pred = net.predict(Xte)
    acc = (pred == ys).mean()
    print(f"\nTEST ACCURACY: {acc * 100:.2f}%  ({(pred == ys).sum()}/{len(ys)} correct)")

    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(ys, pred):
        cm[t, p] += 1
    print("\nPer-class accuracy:")
    for c in range(10):
        print(f"  digit {c}: {cm[c, c] / cm[c].sum() * 100:.1f}%  ({cm[c].sum()} samples)")

    # ---- plots ----
    os.makedirs(args.out, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["loss"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "training_curves.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix (acc {acc*100:.2f}%)")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "confusion_matrix.png"), dpi=130); plt.close(fig)

    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    pick = np.random.default_rng(1).choice(len(xs), 24, replace=False)
    for a, k in zip(axes.ravel(), pick):
        a.imshow(Xte[k].reshape(shape), cmap="gray_r"); a.axis("off")
        ok = pred[k] == ys[k]
        a.set_title(f"pred {pred[k]} / true {ys[k]}", fontsize=8, color="green" if ok else "red")
    fig.suptitle("Sample predictions on test set"); fig.tight_layout()
    fig.savefig(os.path.join(args.out, "sample_predictions.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
