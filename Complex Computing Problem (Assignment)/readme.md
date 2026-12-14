# Multi-Model Ensemble for Noisy Data Classification

A Machine Learning assignment focused on classifying noisy data using multiple machine learning algorithms and ensemble learning techniques.

## Student Information

| Attribute | Details |
|---|---|
| **Name** | Noman Ali |
| **Roll Number** | 24F-AI-202 |
| **Section** | A1 |
| **Course** | Complex Computing Problem |
| **Project Type** | Course Assignment |

## Project Overview

This project demonstrates the performance of different machine learning models on noisy data using the **Breast Cancer Wisconsin (Diagnostic) Dataset** available through Scikit-learn.

Controlled noise was introduced into the dataset to simulate real-world data challenges. Different preprocessing techniques and classification algorithms were applied to evaluate model performance.

## Dataset

- Dataset: Breast Cancer Wisconsin (Diagnostic)
- Total Records: 569
- Data Type: Numerical features
- Source: Scikit-learn

## Data Preprocessing

The following preprocessing techniques were applied:

- Introduced 3% missing values in feature cells.
- Added approximately 1% extreme values.
- Added three irrelevant random features.
- Applied Median Imputation for missing values.
- Used Quantile Clipping to handle extreme values.
- Applied StandardScaler for feature standardization.
- Selected the 15 most informative features using Mutual Information.
- Used pipelines to prevent data leakage.

## Machine Learning Models

Four classification models were implemented:

1. Decision Tree
2. Gaussian Naïve Bayes
3. Support Vector Machine (SVM with RBF Kernel)
4. Bagging Ensemble (100 Decision Trees)

## Model Evaluation

Models were evaluated using 5-Fold Stratified Cross-Validation and a separate 20% test set.

### Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 90.99% | 93.28% | 92.28% | 92.75% |
| Naïve Bayes | 89.01% | 92.16% | 90.18% | 91.14% |
| SVM | 92.09% | 92.98% | 94.74% | 93.79% |
| **Bagging Ensemble** | **92.53%** | **94.08%** | **94.04%** | **94.01%** |

### Test Set Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 92.11% | 93.15% | 94.44% | 93.79% |
| Naïve Bayes | 87.72% | 92.65% | 87.50% | 90.00% |
| **SVM** | **95.61%** | **95.89%** | **97.22%** | **96.55%** |
| Bagging Ensemble | 92.98% | 94.44% | 94.44% | 94.44% |

## Ensemble Learning Justification

The Bagging Ensemble achieved the highest average cross-validation accuracy of 92.53% and an F1-score of 94.01%.

Bagging combines multiple decision trees trained on different bootstrap samples, helping reduce variance and improve model stability when dealing with noisy observations.

However, SVM achieved the best performance on the independent test set, with 95.61% accuracy and a 96.55% F1-score.

This demonstrates that ensemble learning does not always outperform individual machine learning algorithms.

## Overfitting Prevention

The following techniques were used to control overfitting:

- Decision Tree maximum depth: `max_depth=5`
- Cost-complexity pruning: `ccp_alpha=0.001`
- SVM regularization: `C=1.0`
- Five-fold stratified cross-validation.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Conclusion

The project compares individual classification models with an ensemble learning approach on noisy data.

Bagging performed best during cross-validation, while SVM achieved the highest accuracy and F1-score on the final test set.

The results highlight the importance of proper preprocessing, model evaluation, ensemble learning, and overfitting prevention.

---

**Developed by:** Noman Ali  
**Roll Number:** 24F-AI-202
