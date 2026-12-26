# Heart Disease Risk Classification using an MLP

A Multilayer Perceptron (MLP) that predicts whether a patient has heart disease from clinical data.

Mini project for **CM4310 Artificial Neural Networks & Evolutionary Computing**.
Author: Latheeshan Thiruchanduran (225060T)

## Dataset

[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) (id = 45), loaded with `ucimlrepo`.

- 303 patients, 13 features
- 6 missing values (`ca`: 4, `thal`: 2)
- Target: `0` = no disease (164), `1` = disease (139). The original labels 1 to 4 are merged into `1`.

## Method

1. Stratified 80/20 train/test split (242 / 61), made before fitting any transformer.
2. Median imputation and standardization for `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`.
3. Most-frequent imputation and one-hot encoding for `cp`, `restecg`, `slope`, `thal`.
4. Binary features (`sex`, `fbs`, `exang`) kept as they are.
5. Outliers found by the IQR rule are kept, as the values are medically possible.

**Baseline model:** scikit-learn `MLPClassifier`, 22 inputs, one hidden layer of 32 ReLU neurons, sigmoid output, log-loss, Adam (learning rate 0.001), alpha 0.0001, up to 1000 epochs, random seed 42.

## Results (test set)

| Accuracy | Precision | Recall | Specificity | F1-score |
| --- | --- | --- | --- | --- |
| 85.25% | 78.79% | 92.86% | 78.79% | 85.25% |

| | Predicted: no disease | Predicted: disease |
| --- | --- | --- |
| **Actual: no disease** | 26 | 7 |
| **Actual: disease** | 2 | 26 |

Recall matters most in medical screening, because a false negative is a sick patient who may go untreated.

## Experiments

- **Standardization:** 5-fold cross-validation (CV) accuracy was 0.756 with scaling and 0.562 without. The unscaled model scored higher on the single test split (90.16%), but its results varied widely across 10 random seeds.
- **Hidden neurons (8 to 128):** training accuracy rose from 93% to 100% with no gain in CV accuracy, which indicates overfitting. 8 neurons had the highest CV accuracy (0.797).
- **Depth:** adding a second hidden layer did not improve test accuracy or recall.

## How to run

```bash
pip install ucimlrepo scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook 225060T_Heart_Disease_MLP_Project.ipynb
```

You can also upload the notebook to Google Colab and run all cells. An internet connection is needed to download the dataset.

## Limitations

- The test set is small (61 patients), so results can change noticeably with a different split.
- The baseline model overfits (99.17% training accuracy against 85.25% test accuracy).
- This is a coursework project and is not suitable for medical diagnosis.

## Reference

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
