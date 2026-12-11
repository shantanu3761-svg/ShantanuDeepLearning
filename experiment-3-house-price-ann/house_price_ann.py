"""
Experiment 3: House price prediction using an ANN (California Housing dataset).

Concepts: ANN regression, linear output activation, mean squared error, Adam optimizer.
Model   : Input(8) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, Linear)
Output  : predicted vs actual prices, MAE and RMSE (in US dollars).

The dataset (20,640 districts; target = median house value in units of $100,000) is
downloaded by scikit-learn the first time (needs internet).

Run: python house_price_ann.py --epochs 100 --out results
     python house_price_ann.py --demo     # synthetic data, only to test that the code runs
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from nn import MLP, standardize, gradient_check


def load_data(demo):
    if demo:
        rng = np.random.default_rng(0)
        X = rng.standard_normal((4000, 8))
        y = 2.0 + 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2] * X[:, 3] + 0.2 * np.sin(2 * X[:, 4]) \
            + 0.2 * rng.standard_normal(4000)
        y = np.clip(y, 0.15, 5.0)
        return X, y, [f"f{i}" for i in range(8)], "DEMO synthetic data (NOT California Housing)"
    from sklearn.datasets import fetch_california_housing
    try:
        d = fetch_california_housing()
    except Exception as e:
        raise SystemExit("Could not download the California Housing dataset (needs internet).\n"
                         f"Run this on a machine with internet access, e.g. Google Colab.\nDetails: {e}")
    return d.data, d.target, list(d.feature_names), "California Housing (scikit-learn)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    e = gradient_check("relu", "linear", "mse")
    print(f"Gradient check (backprop vs numerical): {e:.2e} ({'OK' if e < 1e-6 else 'FAIL'})")

    X, y, feats, source = load_data(args.demo)
    print(f"Dataset: {source}\n  {X.shape[0]} samples, {X.shape[1]} features: {feats}")
    print(f"  target: median house value, mean ${y.mean()*1e5:,.0f}, range ${y.min()*1e5:,.0f} - ${y.max()*1e5:,.0f}")

    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, random_state=42)
    Xval, Xte, yval, yte = train_test_split(Xtmp, ytmp, test_size=0.50, random_state=42)
    Xtr, Xval, Xte = standardize(Xtr, Xval, Xte)
    ymu, ysd = ytr.mean(), ytr.std()                       # scale the target too (training stats only)
    Ytr, Yval = ((ytr - ymu) / ysd).reshape(-1, 1), ((yval - ymu) / ysd).reshape(-1, 1)
    print(f"Split: train={len(Xtr)} val={len(Xval)} test={len(Xte)}")

    net = MLP([X.shape[1], 64, 32, 1], hidden="relu", output="linear", loss="mse", seed=0)
    hist = net.fit(Xtr, Ytr, Xval, Yval, epochs=args.epochs, batch=args.batch, lr=args.lr)

    pred = net.predict(Xte)[:, 0] * ysd + ymu              # back to $100k units
    mae = float(np.mean(np.abs(pred - yte)))
    rmse = float(np.sqrt(np.mean((pred - yte) ** 2)))
    base_mae = float(np.mean(np.abs(ytr.mean() - yte)))     # naive baseline: always predict the mean
    base_rmse = float(np.sqrt(np.mean((ytr.mean() - yte) ** 2)))
    r2 = 1 - np.sum((pred - yte) ** 2) / np.sum((yte - yte.mean()) ** 2)
    print("\nTEST RESULTS")
    print(f"  MAE : ${mae*1e5:,.0f}   (baseline 'predict the mean': ${base_mae*1e5:,.0f})")
    print(f"  RMSE: ${rmse*1e5:,.0f}   (baseline: ${base_rmse*1e5:,.0f})")
    print(f"  R^2 : {r2:.3f}")

    print("\nPredicted vs actual (first 10 test houses):")
    print(f"  {'actual':>10s} {'predicted':>10s} {'error':>10s}")
    for a, p in list(zip(yte, pred))[:10]:
        print(f"  ${a*1e5:>9,.0f} ${p*1e5:>9,.0f} ${(p-a)*1e5:>+9,.0f}")

    # ---- graphs ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["loss"], label="train"); ax[0].plot(hist["val_loss"], label="validation")
    ax[0].set_title("MSE loss (scaled target)"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[0].set_yscale("log")
    ax[1].scatter(yte * 1e5, pred * 1e5, s=5, alpha=0.4)
    lim = [0, max(yte.max(), pred.max()) * 1e5]
    ax[1].plot(lim, lim, "r--", label="perfect prediction")
    ax[1].set_xlabel("Actual price ($)"); ax[1].set_ylabel("Predicted price ($)")
    ax[1].set_title(f"Predicted vs actual (MAE ${mae*1e5:,.0f}, RMSE ${rmse*1e5:,.0f})", fontsize=10)
    ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "price_prediction.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist((pred - yte) * 1e5, bins=60)
    ax.set_xlabel("Prediction error ($)"); ax.set_ylabel("houses"); ax.set_title("Residuals (predicted - actual)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "residuals.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
