# MODEL-INTERPRETATION

**Final model: tuned Logistic Regression (C = 7.11).** It was the only tuned model that did not overfit (F1 gap 0.0085). On the test set it beat the Day 3 model: F1 0.7656 vs 0.7360, accuracy 0.8324 vs 0.8156.

## 1. Tuning vs Day 3 baseline

All four models were tuned with Optuna (30 trials each, 5-fold stratified CV, F1 as the target).

| Model | Day 3 CV F1 | Tuned CV F1 | Change | Train F1 | F1 gap | Overfitting? |
| --- | --- | --- | --- | --- | --- | --- |
| **Logistic Regression** | 0.7664 | 0.7712 | +0.0048 | 0.7796 | 0.0085 | No |
| Neural Network | 0.7510 | 0.7802 | +0.0292 | 0.8324 | 0.0522 | Slightly |
| XGBoost | 0.7549 | 0.7783 | +0.0234 | 0.8684 | 0.0901 | Yes |
| Random Forest | 0.7516 | 0.7723 | +0.0207 | 0.9411 | 0.1688 | Yes |

Tuning raised every model's CV F1. Logistic Regression gained the least because it has only one setting to tune (`C`). The other models gained more, but their train F1 rose faster than their CV F1.

## 2. How the final model was chosen

1. Drop every model whose F1 gap is above 0.05 (our chosen threshold, not a fixed standard).
2. From the rest, pick the highest CV F1.

The Neural Network had the highest CV F1 (0.7802), but its gap of 0.0522 crossed the limit. Logistic Regression was the only model left. The four CV F1 scores are within 0.01 of each other, so picking the most stable model costs almost nothing.

## 3. Best settings found

| Model | Best settings |
| --- | --- |
| **Logistic Regression** | C = 7.11 |
| Neural Network | layers 64-32, alpha = 0.214, learning_rate_init = 0.00027 |
| XGBoost | 303 trees, max_depth = 2, learning_rate = 0.204, subsample = 0.95, reg_lambda = 6.41 |
| Random Forest | 404 trees, max_depth = 10, min_samples_leaf = 1 |

Random Forest's best settings are its loosest options (deepest trees, smallest leaves). That explains its 0.1688 gap: Optuna chased the CV score, and these settings also let the trees memorise the training data.

## 4. Final test results (tuned Logistic Regression)

| Metric | Day 3 model | Tuned model |
| --- | --- | --- |
| Accuracy | 0.8156 | 0.8324 |
| Precision | 0.8214 | 0.8305 |
| Recall | 0.6667 | 0.7101 |
| F1 | 0.7360 | 0.7656 |
| ROC-AUC | 0.8656 | 0.8692 |

Every metric improved. The test F1 (0.7656) is close to the CV F1 (0.7712), so the model behaves on new data as expected. Recall is still the weakest number: the model misses about 3 in 10 real survivors.

## 5. Top features (SHAP)

**`Title_Mr` drives the model.** Being an adult man ("Mr") is by far the strongest signal against survival. Both methods rank it first, and it carries more than twice the weight of any other feature.

We used two methods on the 179 test passengers:

- **SHAP** shows how much the model leans on each feature for every prediction.
- **Permutation importance** shuffles one feature at a time and measures how much test F1 drops.

![permutation_importance.png](MODEL-INTERPRETATION/permutation_importance.png)

![shap_importance.png](MODEL-INTERPRETATION/shap_importance.png)

| Feature | Mean |SHAP| | Rank | F1 drop when shuffled | Rank |
| --- | --- | --- | --- | --- |
| Title_Mr | 1.27 | 1 | 0.213 | 1 |
| Pclass | 0.51 | 2 | 0.018 | 7 |
| FamilySize | 0.47 | 3 | 0.054 | 2 |
| Has_Cabin | 0.47 | 4 | 0.015 | 8 |
| Fare | 0.31 | 5 | 0.011 | 10 |
| Sex_Pclass_male_1 | 0.30 | 6 | 0.029 | 4 |
| Age | 0.28 | 7 | 0.046 | 3 |
| Sex_male | 0.25 | 8 | 0.024 | 6 |
| Sex_Pclass_female_3 | 0.22 | 9 | −0.002 | 13 |
| Embarked_S | 0.21 | 10 | 0.026 | 5 |
| Sex_Pclass_female_2 | 0.16 | 11 | 0.004 | 12 |
| Sex_Pclass_male_2 | 0.16 | 12 | 0.010 | 11 |
| Title_Rare | 0.11 | 13 | 0.014 | 9 |

**Top 5 features:**

1. **Title_Mr:** an adult man's survival odds fall sharply. This one feature captures both sex and age.
2. **FamilySize:** large families had much lower survival. It is the second-ranked feature by permutation and the third by SHAP.
3. **Pclass:** 3rd class lowers survival, 1st class raises it.
4. **Age:** older passengers were less likely to survive, children more likely.
5. **Has_Cabin:** passengers with a recorded cabin (mostly 1st class) survived more often.

#### **What the SHAP summary plot shows**

![shap_summary.png](MODEL-INTERPRETATION/shap_summary.png)

Each dot is one passenger. A dot to the right raises survival odds, one to the left lowers them. Red means a high feature value, blue a low one.

- **Title_Mr:** red dots (adult men) sit at −1.2; blue dots (everyone else) sit at +1.3.
- **FamilySize:** a few red dots reach −3.9, so very large families get the biggest single push towards "did not survive".
- **Has_Cabin and Fare:** red dots sit on the right, so having a cabin or paying a higher fare raises survival.
- **Pclass and Age:** red dots sit on the left, so 3rd class and older age lower survival.
- **Sex_Pclass_female_2:** 2nd-class women get a strong push up (+0.9).

## 6. Where the model fails (error analysis)

- Overall error rate: 16.8% (30 wrong out of 179).
- Error types: {'correct': 149, 'false_negative': 20, 'false_positive': 10}

| Class | Sex | Passengers | Wrong | Error rate | False positive | False negative | Actually survived |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | male | 30 | 11 | **36.7%** | 3 | 8 | 36.7% |
| 3 | female | 28 | 9 | **32.1%** | 5 | 4 | 50.0% |
| 2 | male | 16 | 2 | 12.5% | 0 | 2 | 18.8% |
| 3 | male | 72 | 6 | 8.3% | 0 | 6 | 13.9% |
| 1 | female | 15 | 1 | 6.7% | 1 | 0 | 93.3% |
| 2 | female | 18 | 1 | 5.6% | 1 | 0 | 94.4% |
| **All** |  | **179** | **30** | **16.8%** | **10** | **20** |  |
- **False positive:** the model said "survived", but the passenger died.
- **False negative:** the model said "died", but the passenger survived.
- The model makes fewer mistakes when a group's outcome is one-sided, and more mistakes when survival in a group is close to 50/50.
- For example, 94% of 1st- and 2nd-class women survived and 86% of 3rd-class men died, so the error rate there is only 6–8%. But only 37% of 1st-class men survived, and exactly 50% of 3rd-class women did, so the model has no clear signal there and the error rate rises to 32–37%.

## Saved files

| File | What it holds |
| --- | --- |
| `src/models/tuned_model.pkl` | Tuned Logistic Regression |
| `src/tuning/results.json` | Best settings, CV F1, train F1 and gap for all 4 models, and the test scores |
| `src/evaluation/shap_summary.png` | SHAP summary (beeswarm) plot |
| `src/evaluation/shap_importance.png` | SHAP feature importance bar chart |
| `src/evaluation/shap_waterfall_passenger0.png` | SHAP explanation of one test passenger |
| `src/evaluation/permutation_importance.png` | Permutation importance chart |
| `src/evaluation/feature_importance.csv` | Both rankings side by side |
| `src/evaluation/error_heatmap.png` | Error rate by class and sex |
| `src/evaluation/error_by_group.csv` | Errors, false positives and false negatives per group |