# Machine Learning (Practical) — Lab #03: Logistic Regression

**Student Information:**
* **Name:** Noman Ali (24F-AI-202)
* **Course:** Machine Learning (Practical) [AI-3202]
* **Department:** BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F)
* **Institution:** Dawood University of Engineering & Technology (DUET), Karachi
* **Instructor:** Engr. Hamza Farooqui

---

## Objective
To implement and evaluate a binary classification model using Logistic Regression on the Breast Cancer Wisconsin dataset, covering exploratory data analysis (EDA), feature standardization, model training, and performance evaluation.

## Abstract
This lab demonstrates the practical application of Logistic Regression for binary classification in medical diagnostics. Using the Breast Cancer dataset from `scikit-learn`, the workflow includes data inspection, checking for missing values, visualizing feature and target distributions, standardizing numerical features via `StandardScaler`, and training a `LogisticRegression` classifier. The trained model is evaluated on unseen test data using accuracy, a confusion matrix, and a detailed classification report (Precision, Recall, and F1-score) to assess its effectiveness in distinguishing between malignant and benign tumors.

## Introduction
Logistic Regression is a fundamental supervised learning algorithm used primarily for binary classification problems. Unlike linear regression, which predicts continuous values, logistic regression applies the sigmoid (logistic) function to map linear combinations of input features into probabilities between $0$ and $1$, enabling discrete class predictions.

In this practical exercise, Logistic Regression is applied to the Breast Cancer dataset provided by `sklearn.datasets`, which contains 30 numeric features computed from digitized images of fine needle aspirate (FNA) of breast masses. Because gradient-based optimization and regularization in logistic regression are sensitive to feature scales, preprocessing with `StandardScaler` is performed prior to model fitting to ensure uniform feature contribution and optimal convergence.

## Conclusion
In this lab, a complete end-to-end machine learning pipeline for binary classification was successfully built using `scikit-learn`. Exploratory Data Analysis confirmed the absence of missing values across all 30 features and revealed the class balance between malignant and benign cases. Standardizing the input features and training a Logistic Regression model yielded a reliable baseline classifier capable of accurately separating tumor classes, as validated through accuracy scoring, confusion matrix analysis, and precision-recall metrics.
