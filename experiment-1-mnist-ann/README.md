# Experiment 1: ANN for Handwritten Digit Recognition (MNIST)

**Objective:** Develop an ANN model to recognize handwritten digits (0-9).
**Dataset:** MNIST (70,000 images, 28x28 grayscale; 60,000 train / 10,000 test).
**Concepts:** input layer, hidden layers, output layer, activation functions, backpropagation.

## Model
Input (784) -> Dense 128 (ReLU) -> Dense 64 (ReLU) -> Dense 10 (Softmax)

- Loss: categorical cross-entropy
- Optimizer: mini-batch gradient descent with Adam
- Backpropagation is implemented by hand in NumPy (`ANN.backward`) and verified
  against numerical gradients (`gradient_check`).

## Run
```
python mnist_ann.py --epochs 20 --out results
```
MNIST is loaded automatically (Keras, then OpenML, or a local `mnist.npz`).
If MNIST cannot be downloaded, the script falls back to scikit-learn's 8x8 digits.

## Output
The script prints loss and accuracy per epoch, the final test accuracy and
per-digit accuracy, and saves graphs to `results/`:
`training_curves.png`, `confusion_matrix.png`, `sample_predictions.png`.

## Result
The images in `results/` were produced on scikit-learn's 8x8 digits fallback
(test accuracy 97.22%). **Re-run on full MNIST and replace the images and this
line with your own MNIST accuracy: ____ %**
