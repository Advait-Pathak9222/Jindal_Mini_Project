# Presentation Slides — Linear Regression on Charpy Impact Data

---

## Slide 1: Problem & Dataset

- **Project**: Linear Regression as a Modelling Tool in Metallurgy
- **Dataset**: `charpy_9meses.csv` (10,960 Charpy impact test records)
- **Source**: [metalurgica-data](https://github.com/elqvixote/metalurgica-data) — HotRolling / LabTest / Charpy
- **Context**: Charpy V-notch tests on hot-rolled steel coils across 5 grades (S235JR, S355MC, DC01, DC06_IF, DP600) over 9 months of production
- **Goal**: Predict impact energy (Joules) from carbon content (wt%) using gradient descent

---

## Slide 2: Variables & Model

- **Input (X)**: Carbon content (`C_%`) — fundamental compositional variable affecting phase balance
- **Output (y)**: Charpy impact energy (`Energía_J`) — measures material toughness (Joules)
- **Physical basis**: Carbon controls the ratio of ferrite to pearlite/cementite. In micro-alloyed structural steels, moderate carbon + controlled rolling → grain refinement → improved toughness
- **Model**: `y = m·x + c` (simple linear regression)
- **Training**: Gradient descent from scratch (no sklearn)
- **Data split**: 80% train / 20% test with Z-score standardisation

---

## Slide 3: Results

- **Final equation**: `Energía_J = 457.11 × C_% + 54.24`
- **Interpretation**: Positive slope — micro-alloyed grades (S355MC, DP600) with slightly higher carbon achieve superior toughness through grain refinement and controlled processing
- **Train MSE (scaled)**: ~0.394
- **Test MSE (scaled)**: ~0.395
- **Plot**: Scatter of all 10,960 data points with best-fit regression line

---

## Slide 4: Hyperparameter Effects

- **Learning rate**: 
  - LR = 0.001 → Slow but stable convergence
  - LR = 0.01 → Fast, smooth convergence (best)
  - LR = 0.1 → May oscillate or diverge
- **Batch size**:
  - BS = 1 (SGD) → Noisy gradient, slow per-epoch wall time
  - BS = 16–32 → Good balance of noise and speed
  - Full-batch → Smoothest loss curve, fastest convergence
- **Epochs**:
  - 50 → Underfit (insufficient training)
  - 100 → Near-convergence
  - 300 → Full convergence, diminishing returns past ~150
- **36 experiments** run across all combinations

---

## Slide 5: Conclusions

- **ML insight**: Gradient descent successfully learns a linear relationship; hyperparameter choice critically affects convergence speed and stability
- **Metallurgical insight**: Carbon content alone is a moderate predictor of toughness; the positive correlation reflects the role of micro-alloying and controlled processing in structural steels
- **Key trade-offs**: Learning rate vs. stability, batch size vs. gradient noise, epochs vs. diminishing returns
- **Limitation**: Simple linear model captures only ~39% of variance — real toughness depends on test temperature, grain size, microstructure, and processing history
- **Future work**: Multi-variable regression (add Mn%, temperature) or polynomial features for better accuracy
