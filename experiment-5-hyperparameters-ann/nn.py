"""
nn.py -- small NumPy neural-network library used by experiments 2-5.

Supports:
  hidden activations : relu, tanh, sigmoid
  output activations : sigmoid (binary), softmax (multiclass), linear (regression)
  losses             : bce (binary cross-entropy), cce (categorical cross-entropy), mse
  optimizer          : Adam, mini-batch
  regularisation     : dropout (inverted), optional L2
Backpropagation is written by hand (see MLP.backward).
"""
import numpy as np


# ---------------- activations ----------------
def _act(name, z):
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    if name == "linear":
        return z
    if name == "softmax":
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    raise ValueError(name)


def _act_grad(name, z, a):
    """Derivative of a hidden activation wrt its pre-activation z (a = activation(z))."""
    if name == "relu":
        return (z > 0).astype(z.dtype)
    if name == "tanh":
        return 1.0 - a ** 2
    if name == "sigmoid":
        return a * (1.0 - a)
    raise ValueError(name)


# ---------------- losses ----------------
def loss_value(kind, P, Y):
    if kind == "bce":
        return float(-np.mean(Y * np.log(P + 1e-12) + (1 - Y) * np.log(1 - P + 1e-12)))
    if kind == "cce":
        return float(-np.mean(np.sum(Y * np.log(P + 1e-12), axis=1)))
    if kind == "mse":
        return float(np.mean((P - Y) ** 2))
    raise ValueError(kind)


def one_hot(y, k=None):
    y = np.asarray(y, dtype=int)
    k = k or int(y.max()) + 1
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1.0
    return out


class MLP:
    def __init__(self, sizes, hidden="relu", output="linear", loss="mse",
                 dropout=0.0, l2=0.0, seed=0):
        self.sizes, self.hidden, self.output, self.loss = sizes, hidden, output, loss
        self.dropout, self.l2 = dropout, l2
        self.rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            scale = np.sqrt(2.0 / n_in) if hidden == "relu" else np.sqrt(1.0 / n_in)
            self.W.append(self.rng.standard_normal((n_in, n_out)) * scale)
            self.b.append(np.zeros((1, n_out)))
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    # ---- forward propagation ----
    def forward(self, X, train=False):
        self.Z, self.A, self.masks = [], [X], []
        a, L = X, len(self.W)
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            self.Z.append(z)
            if i == L - 1:
                a = _act(self.output, z)
                self.masks.append(None)
            else:
                a = _act(self.hidden, z)
                if train and self.dropout > 0:
                    mask = (self.rng.random(a.shape) >= self.dropout) / (1.0 - self.dropout)
                    a = a * mask
                    self.masks.append(mask)
                else:
                    self.masks.append(None)
            self.A.append(a)
        return a

    # ---- backpropagation ----
    def backward(self, Y):
        m, L = Y.shape[0], len(self.W)
        P = self.A[-1]
        if self.loss in ("bce", "cce"):
            dz = (P - Y) / m                      # sigmoid+BCE and softmax+CCE simplify to (P - Y)
            if self.loss == "bce":
                dz = dz / Y.shape[1]
        else:                                     # linear + MSE
            dz = 2.0 * (P - Y) / P.size
        dW, db = [None] * L, [None] * L
        for i in reversed(range(L)):
            dW[i] = self.A[i].T @ dz + self.l2 * self.W[i]
            db[i] = dz.sum(axis=0, keepdims=True)
            if i > 0:
                da = dz @ self.W[i].T
                if self.masks[i - 1] is not None:
                    da = da * self.masks[i - 1]
                z_prev, a_prev = self.Z[i - 1], self.A[i]
                # a_prev contains the dropout mask; recover the pure activation for the derivative
                pure = _act(self.hidden, z_prev)
                dz = da * _act_grad(self.hidden, z_prev, pure)
        return dW, db

    def _adam(self, dW, db, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for i in range(len(self.W)):
            for p, g, m_, v_ in ((self.W, dW, self.mW, self.vW), (self.b, db, self.mb, self.vb)):
                m_[i] = b1 * m_[i] + (1 - b1) * g[i]
                v_[i] = b2 * v_[i] + (1 - b2) * g[i] ** 2
                mh = m_[i] / (1 - b1 ** self.t)
                vh = v_[i] / (1 - b2 ** self.t)
                p[i] -= lr * mh / (np.sqrt(vh) + eps)

    def predict_proba(self, X):
        return self.forward(X, train=False)

    def predict(self, X):
        P = self.predict_proba(X)
        if self.output == "softmax":
            return P.argmax(axis=1)
        if self.output == "sigmoid":
            return (P[:, 0] >= 0.5).astype(int)
        return P

    def _accuracy(self, X, Y):
        P = self.predict_proba(X)
        if self.output == "softmax":
            return float((P.argmax(1) == Y.argmax(1)).mean())
        if self.output == "sigmoid":
            return float(((P[:, 0] >= 0.5) == (Y[:, 0] >= 0.5)).mean())
        return None

    def fit(self, Xtr, Ytr, Xval=None, Yval=None, epochs=50, batch=32, lr=1e-3,
            verbose=True, seed=0):
        rng = np.random.default_rng(seed)
        h = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
        for ep in range(1, epochs + 1):
            perm = rng.permutation(len(Xtr))
            for s in range(0, len(perm), batch):
                bi = perm[s:s + batch]
                self.forward(Xtr[bi], train=True)
                dW, db = self.backward(Ytr[bi])
                self._adam(dW, db, lr)
            h["loss"].append(loss_value(self.loss, self.predict_proba(Xtr), Ytr))
            h["acc"].append(self._accuracy(Xtr, Ytr))
            if Xval is not None:
                h["val_loss"].append(loss_value(self.loss, self.predict_proba(Xval), Yval))
                h["val_acc"].append(self._accuracy(Xval, Yval))
            if verbose and (ep == 1 or ep % max(1, epochs // 10) == 0 or ep == epochs):
                msg = f"Epoch {ep:3d}/{epochs}  loss={h['loss'][-1]:.4f}"
                if h["acc"][-1] is not None:
                    msg += f"  acc={h['acc'][-1]:.4f}"
                if Xval is not None:
                    msg += f"  val_loss={h['val_loss'][-1]:.4f}"
                    if h["val_acc"][-1] is not None:
                        msg += f"  val_acc={h['val_acc'][-1]:.4f}"
                print(msg)
        return h


# ---------------- helpers shared by the experiments ----------------
def standardize(Xtr, *others):
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


def confusion_matrix(y_true, y_pred, k):
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def gradient_check(hidden="relu", output="sigmoid", loss="bce", dropout=0.0, seed=1):
    """Max relative error between analytic and numerical gradients (dropout must be 0)."""
    rng = np.random.default_rng(seed)
    k = {"sigmoid": 1, "softmax": 3, "linear": 1}[output]
    net = MLP([6, 5, 4, k], hidden=hidden, output=output, loss=loss, seed=seed)
    X = rng.standard_normal((8, 6))
    if output == "softmax":
        Y = one_hot(rng.integers(0, k, 8), k)
    elif output == "sigmoid":
        Y = rng.integers(0, 2, (8, 1)).astype(float)
    else:
        Y = rng.standard_normal((8, 1))
    net.forward(X, train=True)
    dW, _ = net.backward(Y)
    worst, h = 0.0, 1e-5
    for li in range(len(net.W)):
        for _ in range(6):
            i = rng.integers(net.W[li].shape[0]); j = rng.integers(net.W[li].shape[1])
            old = net.W[li][i, j]
            net.W[li][i, j] = old + h; lp = loss_value(loss, net.forward(X), Y)
            net.W[li][i, j] = old - h; lm = loss_value(loss, net.forward(X), Y)
            net.W[li][i, j] = old
            num, ana = (lp - lm) / (2 * h), dW[li][i, j]
            worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    return worst


if __name__ == "__main__":
    for hid, out, ls in [("relu", "sigmoid", "bce"), ("relu", "softmax", "cce"),
                         ("relu", "linear", "mse"), ("tanh", "softmax", "cce"),
                         ("sigmoid", "sigmoid", "bce")]:
        e = gradient_check(hid, out, ls)
        print(f"gradient check {hid:7s}+{out:8s}+{ls:3s}: max rel err {e:.2e}  {'OK' if e < 1e-6 else 'FAIL'}")
