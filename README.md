# Linear Regression as a Modelling Tool — Charpy Impact Energy Prediction

## 📋 Overview

This mini-project uses **simple linear regression** (y = mx + c) implemented from scratch with gradient descent to predict **Charpy impact energy** from **carbon content** in hot-rolled steel coils.

## 📦 Dataset

**Source**: [metalurgica-data](https://github.com/elqvixote/metalurgica-data) → `datasets/HotRolling/LabTest/Charpy/charpy_9meses.csv`

| Property | Value |
|---|---|
| Records | 10,960 |
| Steel grades | S235JR, S355MC, DC01, DC06_IF, DP600 |
| Test standard | ASTM E23 / ISO 148-1 |
| Production span | 9 months of simulated production |

**Justification**: The Charpy impact test is the standard method for measuring toughness in structural steels. This dataset links chemical composition to mechanical performance — the core question of metallurgy.

## 🔬 Feature Selection

| Variable | Column | Unit | Role |
|---|---|---|---|
| Carbon content | `C_%` | wt% | Input (X) |
| Impact energy | `Energía_J` | Joules | Output (y) |

**Why carbon?** Carbon is the most influential alloying element in steel. It controls:
- **Phase balance**: Ratio of soft ferrite to hard pearlite/cementite
- **Ductile-to-brittle transition**: Higher carbon shifts the transition temperature upward
- **Toughness vs. hardness trade-off**: More carbon increases hardness but reduces impact toughness

In this dataset, the relationship is **positive** (higher C → higher energy) because the micro-alloyed grades (S355MC, DP600) have slightly higher carbon but achieve superior toughness through controlled rolling and grain refinement via Nb/V/Ti micro-additions.

## 🧮 Final Regression Equation

```
Energía_J = 457.11 × C_%  +  54.24
```

**Interpretation**: For every 0.01% increase in carbon, impact energy increases by ~4.57 J. This reflects how engineered micro-alloyed steels with moderate carbon outperform ultra-low-carbon grades in toughness.

## 🔧 Hyperparameter Observations

| Parameter | Finding |
|---|---|
| **LR = 0.001** | Slow, stable convergence — requires more epochs |
| **LR = 0.01** | Optimal — fast convergence, smooth loss curve |
| **LR = 0.1** | Risk of oscillation/divergence — overshoots the minimum |
| **BS = 1 (SGD)** | Very noisy gradients, slow wall-time due to per-sample updates |
| **BS = 16–32** | Good trade-off: reasonable noise for exploration + speed |
| **Full-batch** | Smoothest curve, deterministic, fastest convergence |
| **50 epochs** | Insufficient — model hasn't converged |
| **100 epochs** | Near convergence |
| **300 epochs** | Full convergence, diminishing returns past ~150 |

### Why large learning rates diverge
Large α causes the parameter update to overshoot the loss minimum. Each gradient step jumps past the optimal point, and the next correction overshoots again — the loss oscillates or grows exponentially.

### Why batch size affects gradient noise
Small batches estimate the gradient from fewer samples, producing a noisy (high-variance) estimate. This noise can help escape shallow local minima but slows convergence. Full-batch GD computes the true gradient, giving smooth, monotonic loss curves.

### Epochs vs. convergence trade-off
More epochs allow the model to refine its parameters. However, beyond convergence, additional epochs waste computation without improving the model. Early stopping or a convergence threshold is the practical solution.

## 📊 Generated Plots

| Plot | Description |
|---|---|
| `plots/scatter_regression.png` | Data scatter + best-fit regression line |
| `plots/loss_vs_epochs_lr.png` | Loss curves for LR = 0.001, 0.01, 0.1 |
| `plots/loss_vs_epochs_batch.png` | Loss curves for BS = 1, 16, 32, full |
| `plots/comparison_summary.png` | Test MSE bar chart across 8 key configs |

## 🗂 Project Structure

```
├── data/charpy_9meses.csv         # Dataset (downloaded from GitHub)
├── linear_regression.py            # Core model (gradient descent from scratch)
├── hyperparameter_experiments.py   # Systematic LR × BS × epochs grid search
├── visualizations.py               # All 4 plots
├── presentation_slides.md          # 5-slide presentation (bullet points)
├── README.md                       # This file
└── plots/                          # Generated plots
```

## ▶️ How to Run

```bash
# 1. Run core model
python linear_regression.py

# 2. Run all 36 hyperparameter experiments
python hyperparameter_experiments.py

# 3. Generate all plots
python visualizations.py
```

**Dependencies**: `numpy`, `pandas`, `matplotlib`
