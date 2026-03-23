"""
==============================================================================
Visualisations — Linear Regression on Charpy Impact Data
==============================================================================
Generates four publication-ready plots:

    1. Scatter plot  +  regression line  (original scale)
    2. Loss vs. epochs for different learning rates  (fixed batch & epochs)
    3. Loss vs. epochs for different batch sizes     (fixed LR & epochs)
    4. Bar chart comparing final Test MSE across key configurations
==============================================================================
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                         # non-interactive backend
import matplotlib.pyplot as plt

from linear_regression import (
    load_data,
    standardize,
    train_test_split,
    LinearRegressionGD,
)

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Global style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.figsize":     (9, 6),
    "axes.titlesize":     14,
    "axes.labelsize":     12,
    "legend.fontsize":    10,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
    "figure.dpi":         150,
    "savefig.bbox":       "tight",
})


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: prepare data once
# ─────────────────────────────────────────────────────────────────────────────

def prepare_data():
    X_raw, y_raw = load_data()
    X_s, X_mu, X_sig = standardize(X_raw)
    y_s, y_mu, y_sig = standardize(y_raw)
    X_tr, X_te, y_tr, y_te = train_test_split(X_s, y_s)
    return {
        "X_raw": X_raw, "y_raw": y_raw,
        "X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te,
        "X_mu": X_mu, "X_sig": X_sig, "y_mu": y_mu, "y_sig": y_sig,
    }


def to_original(m_s, c_s, X_mu, X_sig, y_mu, y_sig):
    """Convert scaled parameters (m, c) back to the original feature scale."""
    m_o = m_s * y_sig / X_sig
    c_o = c_s * y_sig + y_mu - m_s * y_sig * X_mu / X_sig
    return m_o, c_o


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — Scatter + Regression Line
# ─────────────────────────────────────────────────────────────────────────────

def plot_scatter_regression(data):
    """Scatter of raw data with best-fit line (original scale)."""
    model = LinearRegressionGD(lr=0.01, epochs=200, batch_size=32, seed=42)
    model.fit(data["X_tr"], data["y_tr"])

    m_o, c_o = to_original(
        model.m, model.c,
        data["X_mu"], data["X_sig"], data["y_mu"], data["y_sig"],
    )

    fig, ax = plt.subplots()
    ax.scatter(data["X_raw"], data["y_raw"], s=4, alpha=0.25,
               color="#4A90D9", label="Data points")

    x_line = np.linspace(data["X_raw"].min(), data["X_raw"].max(), 200)
    y_line = m_o * x_line + c_o
    ax.plot(x_line, y_line, color="#E74C3C", linewidth=2.5,
            label=f"y = {m_o:.1f}·x + {c_o:.1f}")

    ax.set_xlabel("Carbon Content  (C_%)")
    ax.set_ylabel("Charpy Impact Energy  (J)")
    ax.set_title("Charpy Impact Energy vs Carbon Content\n"
                 "with Linear Regression Fit")
    ax.legend()
    ax.grid(alpha=0.3)
    path = os.path.join(PLOT_DIR, "scatter_regression.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✔ Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — Loss vs Epochs for different Learning Rates
# ─────────────────────────────────────────────────────────────────────────────

def plot_loss_vs_lr(data):
    """Overlay loss curves for LR = 0.001, 0.01, 0.1 (batch=32, epochs=300)."""
    lrs    = [0.001, 0.01, 0.1]
    colors = ["#27AE60", "#2980B9", "#E74C3C"]
    epochs = 300

    fig, ax = plt.subplots()
    for lr, col in zip(lrs, colors):
        model = LinearRegressionGD(lr=lr, epochs=epochs, batch_size=32, seed=42)
        model.fit(data["X_tr"], data["y_tr"])

        # Clip very high losses for readability
        loss = np.array(model.loss_history)
        loss = np.clip(loss, 0, 10)

        ax.plot(range(1, epochs + 1), loss, linewidth=1.8,
                color=col, label=f"LR = {lr}")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE  (standardised)")
    ax.set_title("Loss vs Epochs — Effect of Learning Rate\n"
                 "(batch_size=32, epochs=300)")
    ax.legend()
    ax.grid(alpha=0.3)
    path = os.path.join(PLOT_DIR, "loss_vs_epochs_lr.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✔ Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Loss vs Epochs for different Batch Sizes
# ─────────────────────────────────────────────────────────────────────────────

def plot_loss_vs_batch(data):
    """Overlay loss curves for batch_size = 1, 16, 32, full (LR=0.01, 300 ep)."""
    batches = [1, 16, 32, 0]      # 0 = full-batch
    labels  = ["BS=1 (SGD)", "BS=16", "BS=32", "Full-batch"]
    colors  = ["#E67E22", "#8E44AD", "#2980B9", "#27AE60"]
    epochs  = 300

    fig, ax = plt.subplots()
    for bs, lbl, col in zip(batches, labels, colors):
        model = LinearRegressionGD(lr=0.01, epochs=epochs, batch_size=bs, seed=42)
        model.fit(data["X_tr"], data["y_tr"])

        loss = np.array(model.loss_history)
        loss = np.clip(loss, 0, 10)

        ax.plot(range(1, epochs + 1), loss, linewidth=1.5,
                color=col, alpha=0.85, label=lbl)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE  (standardised)")
    ax.set_title("Loss vs Epochs — Effect of Batch Size\n"
                 "(LR=0.01, epochs=300)")
    ax.legend()
    ax.grid(alpha=0.3)
    path = os.path.join(PLOT_DIR, "loss_vs_epochs_batch.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✔ Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 4 — Bar chart: Test MSE comparison across key configs
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison_bar(data):
    """Bar chart comparing Test MSE for a set of representative configs."""
    configs = [
        {"lr": 0.001, "bs": 32,  "ep": 300},
        {"lr": 0.01,  "bs": 32,  "ep": 300},
        {"lr": 0.1,   "bs": 32,  "ep": 300},
        {"lr": 0.01,  "bs": 1,   "ep": 300},
        {"lr": 0.01,  "bs": 16,  "ep": 300},
        {"lr": 0.01,  "bs": 0,   "ep": 300},
        {"lr": 0.01,  "bs": 32,  "ep": 50},
        {"lr": 0.01,  "bs": 32,  "ep": 100},
    ]

    labels = []
    test_mses = []

    for cfg in configs:
        bs_label = "full" if cfg["bs"] <= 0 else str(cfg["bs"])
        labels.append(f"LR={cfg['lr']}\nBS={bs_label}\nEp={cfg['ep']}")

        model = LinearRegressionGD(
            lr=cfg["lr"], epochs=cfg["ep"],
            batch_size=cfg["bs"], seed=42,
        )
        model.fit(data["X_tr"], data["y_tr"])
        mse = model.compute_mse(data["y_te"], model.predict(data["X_te"]))
        test_mses.append(min(mse, 10))   # cap for readability

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(labels, test_mses, color="#4A90D9", edgecolor="#2C3E50",
                  linewidth=0.8)

    # Annotate bars
    for bar, val in zip(bars, test_mses):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Test MSE  (standardised)")
    ax.set_title("Test MSE — Hyperparameter Comparison")
    ax.grid(axis="y", alpha=0.3)
    path = os.path.join(PLOT_DIR, "comparison_summary.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✔ Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating plots …\n")
    data = prepare_data()

    plot_scatter_regression(data)
    plot_loss_vs_lr(data)
    plot_loss_vs_batch(data)
    plot_comparison_bar(data)

    print(f"\nAll plots saved in  ./{PLOT_DIR}/")
