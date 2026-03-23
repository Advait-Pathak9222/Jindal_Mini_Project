"""
==============================================================================
Hyperparameter Experiments — Linear Regression on Charpy Impact Data
==============================================================================
Systematically varies  learning rate,  batch size,  and  epochs  to study
their effect on convergence, stability, and final model accuracy.

For EACH configuration the script records:
    • loss vs. epoch  (full history)
    • final parameters  (m, c)
    • final MSE on train and test sets
==============================================================================
"""

import itertools
import numpy as np
import pandas as pd

from linear_regression import (
    load_data,
    standardize,
    train_test_split,
    LinearRegressionGD,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  HYPERPARAMETER GRID
# ─────────────────────────────────────────────────────────────────────────────

LEARNING_RATES = [0.001, 0.01, 0.1]
BATCH_SIZES    = [1, 16, 32, 0]        # 0 = full-batch
EPOCHS_LIST    = [50, 100, 300]


def batch_label(bs: int, n: int) -> str:
    """Human-readable batch-size label."""
    return "full" if bs <= 0 else str(bs)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  RUN ALL EXPERIMENTS
# ─────────────────────────────────────────────────────────────────────────────

def run_experiments():
    # --- Data preparation (same for every run) ---
    X_raw, y_raw = load_data()
    X_scaled, X_mu, X_sig = standardize(X_raw)
    y_scaled, y_mu, y_sig = standardize(y_raw)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled)

    n_train = len(X_train)
    results = []

    total = len(LEARNING_RATES) * len(BATCH_SIZES) * len(EPOCHS_LIST)
    print(f"Running {total} experiments …\n")

    for lr, bs, epochs in itertools.product(LEARNING_RATES, BATCH_SIZES, EPOCHS_LIST):
        model = LinearRegressionGD(lr=lr, epochs=epochs, batch_size=bs, seed=42)

        try:
            model.fit(X_train, y_train)
            train_mse = model.compute_mse(y_train, model.predict(X_train))
            test_mse  = model.compute_mse(y_test,  model.predict(X_test))

            # Check for divergence (NaN or very large loss)
            diverged = (
                np.isnan(train_mse) or np.isinf(train_mse) or train_mse > 1e6
            )
        except (OverflowError, FloatingPointError):
            train_mse = float("inf")
            test_mse  = float("inf")
            diverged  = True
            model.m   = float("nan")
            model.c   = float("nan")
            model.loss_history = []

        results.append({
            "lr":            lr,
            "batch_size":    batch_label(bs, n_train),
            "epochs":        epochs,
            "m":             model.m,
            "c":             model.c,
            "train_mse":     train_mse,
            "test_mse":      test_mse,
            "diverged":      diverged,
            "loss_history":  model.loss_history,
        })

    return results, {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "X_mu": X_mu, "X_sig": X_sig,
        "y_mu": y_mu, "y_sig": y_sig,
        "X_raw": X_raw, "y_raw": y_raw,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DISPLAY SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(results):
    """Print a readable comparison table."""
    header = f"{'LR':>8}  {'Batch':>6}  {'Epochs':>6}  {'Train MSE':>12}  {'Test MSE':>12}  {'m':>10}  {'c':>10}  {'Status':>10}"
    print("─" * len(header))
    print(header)
    print("─" * len(header))

    for r in results:
        status = "DIVERGED" if r["diverged"] else "OK"
        if r["diverged"]:
            print(f"{r['lr']:>8.4f}  {r['batch_size']:>6}  {r['epochs']:>6}  "
                  f"{'—':>12}  {'—':>12}  {'—':>10}  {'—':>10}  {status:>10}")
        else:
            print(f"{r['lr']:>8.4f}  {r['batch_size']:>6}  {r['epochs']:>6}  "
                  f"{r['train_mse']:>12.6f}  {r['test_mse']:>12.6f}  "
                  f"{r['m']:>10.6f}  {r['c']:>10.6f}  {status:>10}")

    print("─" * len(header))


# ─────────────────────────────────────────────────────────────────────────────
# 4.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results, data_info = run_experiments()
    print_summary(results)

    # Find best non-diverged configuration
    valid = [r for r in results if not r["diverged"]]
    if valid:
        best = min(valid, key=lambda r: r["test_mse"])
        print(f"\n★  Best config → LR={best['lr']}, Batch={best['batch_size']}, "
              f"Epochs={best['epochs']}  |  Test MSE={best['test_mse']:.6f}")
