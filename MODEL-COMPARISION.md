# MODEL-COMPARISION

**Best model: LogisticRegression**, with a cross-validation F1 of 0.7664 and a test F1 of 0.7360.

## Setup

- **Data:** Day 2 scaled train/test files, using only the features chosen by RFE (`selected_features.json`).
- **Models:** Logistic Regression, Random Forest, XGBoost, Neural Network (MLP).
- **Validation:** 5-fold stratified cross-validation on the training data. Each fold keeps the same survived/died ratio.
- **Selection metric:** F1, because it balances precision and recall and is not fooled by the 62/38 class split.
- **Test set:** used once, only for the winning model.

## Cross-validation results

Averages over the 5 folds, sorted by F1.

| Model | Accuracy | Precision | Recall | F1 (CV) | ROC-AUC | Train F1 | F1 gap | Overfitting? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **LogisticRegression** (best) | 0.8314 | 0.8196 | 0.7218 | 0.7664 | 0.8781 | 0.7767 | 0.0103 | No |
| XGBoost | 0.8202 | 0.7984 | 0.7180 | 0.7549 | 0.8915 | 0.9062 | 0.1513 | Yes |
| RandomForest | 0.8245 | 0.8258 | 0.6923 | 0.7516 | 0.8855 | 0.8407 | 0.0891 | Yes |
| NeuralNetwork | 0.8132 | 0.7679 | 0.7361 | 0.7510 | 0.8636 | 0.8847 | 0.1337 | Yes |

## Why LogisticRegression won

- Highest CV F1 (0.7664), ahead of XGBoost (0.7549).
- Smallest risk of overfitting: train F1 0.7767 vs CV F1 0.7664, a gap of 0.0103.
- Simple, fast, and easy to explain: each feature gets a weight.
- On a small dataset (about 700 training rows), a simple model often does as well as complex ones.
- XGBoost has the highest ROC-AUC (0.8915), but its F1 gap of 0.1513 shows overfitting, so LogisticRegression is the safer pick.

## Overfitting check (train F1 vs CV F1)

A gap above 0.05 means the model learned the training data too closely.

- **LogisticRegression:** gap 0.0103, below 0.05. No sign of overfitting.
- **RandomForest:** train F1 0.8407 vs CV F1 0.7516 (gap 0.0891). It fits the training data better than new data, so it is overfitting.
- **XGBoost:** train F1 0.9062 vs CV F1 0.7549 (gap 0.1513). It fits the training data better than new data, so it is overfitting.
- **NeuralNetwork:** train F1 0.8847 vs CV F1 0.7510 (gap 0.1337). It fits the training data better than new data, so it is overfitting.

## Final test results (LogisticRegression)

| Metric | Score |
| --- | --- |
| Accuracy | 0.8156 |
| Precision | 0.8214 |
| Recall | 0.6667 |
| F1 | 0.7360 |
| ROC-AUC | 0.8656 |

The test F1 (0.7360) is close to the CV F1 (0.7664), so the model behaves on new data about as expected.

Confusion matrix: `src/evaluation/confusion_matrix.png`

## Saved files

| File | What it holds |
| --- | --- |
| `src/models/best_model.pkl` | The trained LogisticRegression model |
| `src/evaluation/metrics.json` | CV scores for all 4 models and the test scores |
| `src/evaluation/confusion_matrix.png` | Test-set confusion matrix of the best model |