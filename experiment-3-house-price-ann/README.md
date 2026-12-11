# Experiment 3: House Price Prediction Using ANN

**Objective:** Predict house prices from input features.
**Dataset:** California Housing (20,640 districts, 8 features; target = median house value, in $100,000).
**Concepts:** ANN regression, linear output activation, mean squared error, Adam optimizer.

## Model
Input(8) -> Dense 64 (ReLU) -> Dense 32 (ReLU) -> Dense 1 (**Linear**), loss = MSE, Adam.
Inputs and the target are standardised using training-set statistics. A linear output is used because
the price can be any real number, so no squashing activation is applied.

## Evaluation
- **MAE**: average absolute error, in dollars.
- **RMSE**: square root of the mean squared error, in dollars (penalises large mistakes more).
- Compared with a naive baseline that always predicts the average price, plus R^2.
- Table of predicted vs actual prices, predicted-vs-actual scatter plot and residual histogram.

## Run
The dataset is downloaded by scikit-learn the first time (needs internet; Colab works):
```
python house_price_ann.py --epochs 100 --out results
```
`--demo` uses synthetic data just to test the code; its numbers mean nothing.

## Results
Run on the real dataset, then paste your numbers here (graphs are saved in `results/`):

| MAE | RMSE | R^2 |
|---|---|---|
| $ 35,834 | $ 53,716 | $ 114,992 |
