# Experiment 2: Email/SMS Spam Classification Using ANN

**Objective:** Classify messages as spam or non-spam.
**Dataset:** SMS Spam Collection (5,574 messages, about 13% spam).
**Concepts:** data preprocessing, feature extraction, ANN classification, sigmoid activation.

## Pipeline
1. **Preprocessing** (`clean`): lower-case, mask URLs and numbers, remove punctuation.
2. **Split:** 70% train / 15% validation / 15% test (stratified, because spam is the minority class).
3. **Feature extraction:** TF-IDF, top 2,000 words, fitted on the training set only (no leakage).
4. **Model:** Input(2000) -> Dense 64 (ReLU) -> Dense 1 (**Sigmoid**), loss = binary cross-entropy, Adam.
5. **Evaluation:** confusion matrix, accuracy, precision, recall, F1 (spam = positive class).

## Run
Get the data (the script downloads it automatically if it has internet access), or put
`SMSSpamCollection` (UCI) or `spam.csv` (Kaggle) in this folder, then:
```
python spam_ann.py --epochs 30 --out results
```
`python spam_ann.py --demo` runs on tiny synthetic data just to check the code works; its numbers mean nothing.

## Why precision and recall, not only accuracy
With about 13% spam, a model that says "not spam" every time is already 87% accurate. Precision tells
you how many flagged messages really were spam; recall tells you how much spam was caught.

## Results
Run on the real dataset, then paste your numbers here (graphs are saved in `results/`):

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 98.45 % | 97.09 % | 92 % | 94.75 % |
