"""
==============================================================================
Linear Regression from Scratch — Charpy Impact Energy Prediction
==============================================================================
Dataset  : charpy_9meses.csv  (metalurgica-data repository)
Model    : y = m·x + c   (simple linear regression via gradient descent)
Feature  : X = Carbon content (C_%)
Target   : y = Charpy impact energy (Energía_J)

Metallurgical basis:
    Higher carbon content promotes the formation of cementite (Fe₃C) and
    pearlite, which increase hardness but reduce ductility and toughness.
    Therefore, Charpy impact energy (a measure of toughness) is expected
    to decrease with increasing carbon content.
==============================================================================
"""

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING & PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

def load_data(filepath: str = "data/charpy_9meses.csv"):
    """Load the Charpy dataset and extract the relevant columns."""
    df = pd.read_csv(filepath)
    X = df["C_%"].values      # Carbon weight-percent
    y = df["Energía_J"].values # Charpy impact energy (Joules)
    return X, y


def standardize(arr: np.ndarray):
    """Z-score standardisation: (x - μ) / σ.  Returns (scaled, mean, std)."""
    mu  = arr.mean()
    sig = arr.std()
    return (arr - mu) / sig, mu, sig


def train_test_split(X, y, test_ratio=0.2, seed=42):
    """Split arrays into random train / test subsets."""
    rng = np.random.default_rng(seed)
    n   = len(X)
    idx = rng.permutation(n)
    cut = int(n * (1 - test_ratio))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  LINEAR REGRESSION MODEL  (gradient descent from scratch)
# ─────────────────────────────────────────────────────────────────────────────

class LinearRegressionGD:
    """
    Simple linear regression  y = m·x + c
    trained with (mini-batch) gradient descent.

    Parameters
    ----------
    lr         : float   – learning rate  (α)
    epochs     : int     – number of full passes over the training set
    batch_size : int     – samples per gradient update (0 = full-batch)
    seed       : int     – for reproducible mini-batch shuffling
    """

    def __init__(self, lr=0.01, epochs=100, batch_size=0, seed=42):
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self.seed       = seed
        # Parameters to learn
        self.m = 0.0   # slope
        self.c = 0.0   # intercept
        # Training history
        self.loss_history = []

    # ── forward pass ────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Compute y_hat = m·X + c."""
        return self.m * X + self.c

    # ── loss function ───────────────────────────────────────────────
    @staticmethod
    def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean Squared Error."""
        return float(np.mean((y_true - y_pred) ** 2))

    # ── training loop ───────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the model using (mini-batch) gradient descent.

        Gradients for MSE loss  L = (1/n) Σ (y_i - (m·x_i + c))²:
            ∂L/∂m = (-2/n) Σ x_i·(y_i - ŷ_i)
            ∂L/∂c = (-2/n) Σ     (y_i - ŷ_i)
        """
        n   = len(X)
        rng = np.random.default_rng(self.seed)
        bs  = n if self.batch_size <= 0 else self.batch_size

        for epoch in range(self.epochs):
            # Shuffle for stochastic / mini-batch GD
            idx = rng.permutation(n)
            X_shuffled = X[idx]
            y_shuffled = y[idx]

            # Mini-batch updates
            for start in range(0, n, bs):
                end    = min(start + bs, n)
                X_b    = X_shuffled[start:end]
                y_b    = y_shuffled[start:end]
                y_pred = self.predict(X_b)
                error  = y_b - y_pred
                nb     = len(X_b)

                # Gradient computation
                dm = (-2.0 / nb) * np.dot(X_b, error)
                dc = (-2.0 / nb) * np.sum(error)

                # Parameter update
                self.m -= self.lr * dm
                self.c -= self.lr * dc

            # Record epoch-level loss on the FULL training set
            epoch_loss = self.compute_mse(y, self.predict(X))
            self.loss_history.append(epoch_loss)

        return self

    # ── convenience ─────────────────────────────────────────────────
    def params(self):
        """Return a dict with the learned parameters."""
        return {"m": self.m, "c": self.c}


# ─────────────────────────────────────────────────────────────────────────────
# 3.  MAIN  — train default model and report results
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # Load data
    X_raw, y_raw = load_data()
    print(f"Loaded {len(X_raw)} samples.")
    print(f"  Carbon (C_%)  : min={X_raw.min():.4f},  max={X_raw.max():.4f}")
    print(f"  Energy  (J)   : min={y_raw.min():.2f},  max={y_raw.max():.2f}\n")

    # Standardise features (helps gradient descent converge smoothly)
    X_scaled, X_mu, X_sig = standardize(X_raw)
    y_scaled, y_mu, y_sig = standardize(y_raw)

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled)
    print(f"Train samples: {len(X_train)}   |   Test samples: {len(X_test)}\n")

    # Fit model (default hyperparameters)
    model = LinearRegressionGD(lr=0.01, epochs=200, batch_size=32, seed=42)
    model.fit(X_train, y_train)

    # Evaluate
    train_mse = model.compute_mse(y_train, model.predict(X_train))
    test_mse  = model.compute_mse(y_test,  model.predict(X_test))

    print("─── Default Model Results ───")
    print(f"  Learning rate : {model.lr}")
    print(f"  Batch size    : {model.batch_size}")
    print(f"  Epochs        : {model.epochs}")
    print(f"  m (scaled)    : {model.m:.6f}")
    print(f"  c (scaled)    : {model.c:.6f}")
    print(f"  Train MSE     : {train_mse:.6f}")
    print(f"  Test  MSE     : {test_mse:.6f}\n")

    # Convert learned parameters back to original scale
    #   y_scaled = m * x_scaled + c
    #   (y - y_mu)/y_sig = m * (x - x_mu)/x_sig + c
    #   y = (m * y_sig / x_sig) * x  +  (c * y_sig + y_mu - m * y_sig * x_mu / x_sig)
    m_orig = model.m * y_sig / X_sig
    c_orig = model.c * y_sig + y_mu - model.m * y_sig * X_mu / X_sig

    print("─── Final Regression Equation (original scale) ───")
    print(f"  Energía_J = {m_orig:.2f} × C_%  +  {c_orig:.2f}")
    print()
    print("─── Metallurgical Interpretation ───")
    if m_orig < 0:
        print("  The negative slope confirms that increasing carbon content")
        print("  reduces Charpy impact energy.  This is because higher carbon")
        print("  promotes cementite (Fe₃C) and pearlite formation, which")
        print("  increases hardness but makes the steel more brittle,")
        print("  thereby lowering toughness measured by the Charpy test.")
    else:
        print("  The positive slope indicates that, in this dataset of hot-rolled")
        print("  steels, grades with moderately higher carbon (e.g. S355MC, DP600)")
        print("  achieve HIGHER toughness.  This is because these are micro-alloyed")
        print("  steels where controlled rolling and grain refinement (via Nb, V, Ti)")
        print("  outweigh the embrittling effect of carbon.  The higher-carbon grades")
        print("  in this dataset are engineered for structural applications requiring")
        print("  both strength AND toughness — hence the positive correlation.")


if __name__ == "__main__":
    main()
