# Employee Attrition Prediction using Voting Classifier

## Project overview

Employee attrition is a supervised binary classification problem. This project predicts whether an employee's recorded attrition status is **Yes** or **No**, using a Voting Classifier that combines Logistic Regression, Random Forest and Support Vector Machine (SVM). The project compares Soft Voting and Hard Voting against the individual classifiers and a majority-class baseline.

The aim is to study attrition-related patterns and support voluntary, non-punitive retention planning. This is an educational ML project, not a validated personnel-decision system.

## Dataset

- **File:** `HR_Employee_Attrition.csv`
- **Records:** 1,470
- **Original columns:** 35
- **Target:** `Attrition` (`No` = 0, `Yes` = 1)
- **Class distribution:** 1,233 No (83.88%), 237 Yes (16.12%)
- **Missing values / exact duplicate rows:** 0 / 0 in the supplied file
- **Model input features:** 27 before encoding

Constant columns (`EmployeeCount`, `Over18`, `StandardHours`) and `EmployeeNumber` are removed. `Age`, `Gender` and `MaritalStatus` are excluded from predictors as a precaution against direct use of demographic information; this alone does not guarantee fairness.

## Repository structure

```text
Employee-Attrition-Prediction/
├── HR_Employee_Attrition.csv
├── Employee_Attrition_Prediction_Voting_Classifier.ipynb
└── README.md
```

Use the supplied CSV alongside the notebook. No additional dataset or external download is required. Running the optional export cell with `SAVE_MODEL = True` also creates `employee_attrition_voting_model.pkl`.

## Technologies used

- Python 3
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn (version 1.2 or later; tested with 1.8.0)
- Joblib, Jupyter Notebook / Google Colab

## Implementation workflow

1. Load the dataset and inspect its records, missing values, duplicate rows and class distribution.
2. Remove constant, identifier and selected demographic columns. Encode the binary target.
3. Perform a stratified 80:20 split (1,176 training and 294 testing records).
4. Explore the training data using class distribution, group attrition rates and box plots.
5. Preprocess numerical and categorical features inside a scikit-learn pipeline with imputation, scaling and one-hot encoding.
6. Train Logistic Regression, Random Forest and RBF SVM with balanced class weights.
7. Create equal-weight Hard and Soft Voting ensembles and compare with a majority baseline.
8. Run five-fold stratified cross-validation on training data and evaluate on the held-out test set.
9. Visualize the confusion matrix, ROC curves, precision–recall curves and comparison chart; inspect aggregate subgroup errors and demonstrate predictions.

## Algorithms

| Model | Description |
| --- | --- |
| Logistic Regression | Learns a linear relationship between predictors and attrition. |
| Random Forest | Combines decision trees to learn nonlinear patterns. |
| SVM (RBF) | Learns a nonlinear boundary between attrition classes. |
| Hard Voting | Predicts the class with the most votes from the three base models. |
| Soft Voting (primary) | Averages the three models' class probabilities and predicts the class with the highest average. |

The base models are diverse by design. Soft Voting does not necessarily beat individual models on all metrics.

## Evaluation results

Actual results from the supplied dataset, using `random_state=42` and the notebook's fixed hyperparameters. Scores shown here are for the held-out 20% test partition; there are 47 attrition cases in that partition. Precision, recall and F1 refer to the **Yes** class. Cross-validation scores are shown separately in the notebook.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.8401 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1599 |
| Logistic Regression | 0.7653 | 0.7139 | 0.3659 | 0.6383 | 0.4651 | 0.7801 | 0.5433 |
| Random Forest | 0.8469 | 0.5385 | 0.6667 | 0.0851 | 0.1509 | 0.7642 | 0.4454 |
| SVM (RBF) | 0.8129 | 0.7336 | 0.4394 | 0.6170 | 0.5133 | 0.8044 | 0.6033 |
| Hard Voting | 0.8401 | 0.7412 | 0.5000 | 0.5957 | 0.5437 | N/A | N/A |
| Soft Voting | 0.8741 | 0.6925 | 0.6667 | 0.4255 | 0.5195 | 0.8019 | 0.5884 |

`N/A` means the classifier does not provide probabilities (Hard Voting). Values may vary slightly with package versions.

### Soft Voting summary

- Accuracy: **87.41%**
- Precision (Yes): **66.67%**
- Recall (Yes): **42.55%**
- F1-score: **0.5195**
- ROC-AUC: **0.8019**
- Average precision: **0.5884**
- Confusion matrix: TN = 237, FP = 10, FN = 27, TP = 20.

The notebook defines Soft Voting as the primary model before evaluating the test set. The highest training cross-validation F1 was obtained by **Hard Voting**; the highest held-out F1 was obtained by **Hard Voting** (descriptive comparison only). The accuracy of an all-No baseline demonstrates why minority-class performance matters. Soft Voting has the highest accuracy but detects only 20 of 47 actual attrition cases. Hard Voting detects 28 of 47 and has higher F1 and recall, making it a useful candidate for further training-only validation of attrition detection.

## How to run

1. Put the notebook and `HR_Employee_Attrition.csv` in the same folder.
2. Open a terminal in that folder and install dependencies:

   ```bash
   pip install pandas numpy matplotlib seaborn "scikit-learn>=1.2" joblib notebook
   ```

3. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Open `Employee_Attrition_Prediction_Voting_Classifier.ipynb` and choose **Run All**. In Google Colab, upload the same CSV to the working directory and run all cells.

## Limitations and future improvements

- Historical data from one sample cannot establish future or cross-organization performance, or explain the causes of attrition.
- Class imbalance can lead to false positives and missed attrition cases; compare F1, recall, precision and average precision, not accuracy alone.
- Validate probability calibration, tune hyperparameters and voting weights within training data, and use temporal/external validation before considering any operational use.
- Demographic exclusions do not eliminate proxy discrimination; more comprehensive fairness evaluation and domain review are required.
- Use aggregate insights for supportive initiatives, not for punitive, exclusionary or automated individual employment decisions.

## Conclusion

This project implements a reproducible end-to-end ensemble classification workflow, from data exploration to evaluation and prediction demonstration. It shows how voting combines diverse base models while highlighting trade-offs in detecting a minority class.