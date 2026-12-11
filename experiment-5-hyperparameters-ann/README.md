# Experiment 5: Effect of Hidden Layers and Hyperparameters on ANN Performance

**Objective:** Study how ANN architecture and hyperparameters affect performance.
**Dataset:** Breast Cancer Wisconsin (569 samples, 30 features, benign vs malignant).
**Concepts:** number of hidden layers and neurons, learning rate, batch size, epochs, dropout.

## Method
Ten ANN configurations are trained for 100 epochs on the same split (227 train / 171 validation / 171 test;
the training set is kept small on purpose so overfitting is visible). All use ReLU hidden layers, a sigmoid
output, binary cross-entropy and Adam. Each run is labelled **underfitting / good fit / overfitting** by a simple
rule (see `diagnose` in the script): underfitting = poor on the training data itself; overfitting = validation loss
more than 0.08 above training loss, or training accuracy more than 3 points above validation accuracy.

## Run
```
python hyperparameters_ann.py --epochs 100 --out results
```

## Results (accuracy after 100 epochs)
| Config | Change | Train | Val | Test | Diagnosis |
|---|---|---|---|---|---|
| A | baseline: 1 hidden layer x 16 | 0.991 | 0.971 | 0.953 | good fit |
| B | no hidden layer (logistic regression) | 0.965 | 0.971 | 0.942 | good fit |
| C | deeper: 3 x 32 | 1.000 | 0.971 | 0.971 | overfitting |
| D | wide: 1 x 256 | 1.000 | 0.988 | 0.959 | good fit |
| E | tiny learning rate 1e-5 | 0.520 | 0.556 | 0.526 | **underfitting** |
| F | large learning rate 0.5 | 1.000 | 0.953 | 0.947 | overfitting (unstable training) |
| G | batch size = whole training set | 0.956 | 0.965 | 0.930 | good fit (still learning) |
| H | batch size 4 | 1.000 | 0.977 | 0.959 | good fit |
| I | big model 2 x 128, no dropout | 1.000 | 0.953 | 0.971 | overfitting |
| J | big model 2 x 128 + dropout 0.5 | 1.000 | 0.988 | 0.965 | good fit |

Epochs (baseline A): validation loss keeps improving slowly up to 300 epochs on this data (5 epochs: val acc 0.883;
20: 0.953; 50: 0.971; 300: 0.977), so more epochs mainly widen the train-validation gap here.

## What the results show
- **Hidden layers / neurons:** a model with no hidden layer already reaches about 94-97%; deeper or wider models fit the
  training data perfectly (train 1.000) but their validation loss is higher than their training loss (C, I): overfitting.
- **Learning rate:** 1e-5 barely moves in 100 epochs (underfitting, E); 0.5 is too large: the loss jumps around early and the
  validation loss settles far above the training loss (F).
- **Batch size:** the full-batch run (G) makes few updates per epoch, so it is still improving at epoch 100; small batches (H)
  learn faster per epoch.
- **Dropout:** the same big model with dropout 0.5 (J) has the lowest validation loss of all (0.046 vs 0.099 for I), so dropout
  reduced the overfitting.
- Test accuracies differ by only 1-3 samples out of 171, so the test column alone cannot rank the good models; use the loss curves.

Graphs: `results/loss_curves.png`, `results/accuracy_curves.png`, `results/accuracy_comparison.png`; table in `results/results.csv`.
