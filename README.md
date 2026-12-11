# CSA3007 Deep Learning: CAT-1 Experiments

All five experiments use ANNs written in NumPy, with backpropagation implemented by hand and
checked against numerical gradients. (Experiment 1 has its own self-contained script; experiments
2-5 share `nn.py`, a copy of which sits inside each experiment folder.)

| # | Experiment | Dataset | Folder |
|---|------------|---------|--------|
| 1 | Handwritten digit recognition | MNIST | [experiment-1-mnist-ann](experiment-1-mnist-ann) |
| 2 | Spam classification | SMS Spam Collection | [experiment-2-spam-ann](experiment-2-spam-ann) |
| 3 | House price prediction | California Housing | [experiment-3-house-price-ann](experiment-3-house-price-ann) |
| 4 | Multiclass flower classification | Iris | [experiment-4-iris-ann](experiment-4-iris-ann) |
| 5 | Hidden layers and hyperparameters | Breast Cancer Wisconsin | [experiment-5-hyperparameters-ann](experiment-5-hyperparameters-ann) |

## Setup
```
pip install -r requirements.txt
```
Then `cd` into an experiment folder and follow its README. Experiments 2 and 3 download their
datasets, so they need an internet connection (Google Colab works).
