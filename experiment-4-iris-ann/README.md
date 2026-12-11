# Experiment 4: Multiclass Flower Classification Using ANN

**Objective:** Classify flowers into species.
**Dataset:** Iris (150 samples; 4 measurements; 3 species: setosa, versicolor, virginica).
**Concepts:** multiclass classification, softmax, categorical cross-entropy, one-hot encoding.

## Model
Input(4) -> Dense 16 (ReLU) -> Dense 8 (ReLU) -> Dense 3 (**Softmax**), loss = categorical cross-entropy, Adam.
Labels are one-hot encoded (`1 -> [0, 1, 0]`). Split: 70% train / 15% validation / 15% test (stratified).

## Run
```
python iris_ann.py --epochs 200 --out results
```
Iris ships with scikit-learn, so no download is needed.

## Result (200 epochs)
**Test accuracy: 95.65%** (22 of 23 test flowers). The one mistake was a virginica predicted as versicolor,
the two species whose measurements overlap. Setosa and versicolor were classified 100% correctly.
Graphs: `results/training_curves.png`, `results/confusion_matrix.png`.

Note: the test set has only 23 flowers, so one flower is about 4 percentage points. The validation loss
rises slowly after the first ~20 epochs while training loss keeps falling, a mild sign of overfitting
on such a tiny dataset; fewer epochs would give a similar accuracy.
