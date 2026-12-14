# Machine Learning (Practical) — Lab #06: Support Vector Machine (SVM)

**Student Information:**
* **Name:** Noman Ali (24F-AI-202)
* **Course:** Machine Learning (Practical) [AI-3202]
* **Department:** BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F)
* **Institution:** Dawood University of Engineering & Technology (DUET), Karachi
* **Instructor:** Engr. Hamza Farooqui[cite: 3]

---

## Objective
To implement a Support Vector Machine (SVM) classifier for binary classification on the Breast Cancer Wisconsin dataset, optimize its hyperparameters using 5-fold cross-validated Grid Search (`GridSearchCV`), and evaluate its generalization performance using classification metrics and a confusion matrix[cite: 3].

## Abstract
This lab explores the implementation and hyperparameter optimization of a Support Vector Machine (SVM) classifier for binary medical classification using the Breast Cancer dataset from `scikit-learn`[cite: 3]. After verifying data integrity and partitioning the observations into an 80% training set and a 20% stratified test set, an integrated preprocessing and modeling pipeline combining `StandardScaler` and `SVC` is constructed[cite: 3]. Hyperparameter tuning is executed via 5-fold `GridSearchCV` across regularization parameter `C`, kernel types (`linear`, `rbf`), and kernel coefficients (`scale`, `auto`)[cite: 3]. The resulting optimal linear SVM model is evaluated on unseen test instances using Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix[cite: 3].

## Introduction
Support Vector Machines (SVMs) are supervised learning models designed to find an optimal separating hyperplane that maximizes the margin between distinct classes in feature space[cite: 3]. Through the use of kernel functions, SVMs can construct both linear and non-linear decision boundaries, while regularization hyperparameters govern the trade-off between margin width and misclassification penalties[cite: 3]. Because SVMs rely on distance calculations in multidimensional space, feature scaling is essential to ensure all attributes contribute proportionally to the decision boundary[cite: 3].

In this practical exercise, an `SVC` pipeline paired with `StandardScaler` is trained on the Breast Cancer dataset (`569` samples and `30` continuous features)[cite: 3]. By systematically tuning `C`, `kernel`, and `gamma` via 5-fold cross-validation (`GridSearchCV`), the workflow identifies the most effective model configuration before evaluating its predictive accuracy on the held-out test partition (`114` samples)[cite: 3].

## Conclusion
In this lab, a standardized Support Vector Machine pipeline was successfully built, tuned, and evaluated on the Breast Cancer dataset[cite: 3]. Five-fold cross-validated Grid Search identified `C=0.1`, `kernel='linear'`, and `gamma='scale'` as the optimal hyperparameter configuration, achieving a mean cross-validation accuracy of **97.80%**[cite: 3]. When evaluated on the unseen test split, the tuned model achieved an accuracy of **98.25%**, with precision, recall, and F1-score all reaching **98.61%** (misclassifying only 2 out of 114 test samples)[cite: 3]. These results confirm that proper feature scaling combined with systematic hyperparameter tuning enables SVMs to achieve high diagnostic accuracy[cite: 3].
