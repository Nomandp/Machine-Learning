# Machine Learning (Practical) — Lab #08: K-Nearest Neighbors (KNN) Classifier

**Student Information:**
* **Name:** Noman Ali (24F-AI-202)
* **Course:** Machine Learning (Practical) [AI-3202]
* **Department:** BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F)
* **Institution:** Dawood University of Engineering & Technology (DUET), Karachi
* **Instructor:** Engr. Hamza Farooqui[cite: 5]

---

## Objective
To implement a K-Nearest Neighbors (KNN) classifier on the Breast Cancer Wisconsin dataset, perform data preprocessing including categorical encoding and feature scaling, and analyze how varying the hyperparameter $K$ impacts classification performance[cite: 5].

## Abstract
This lab demonstrates the implementation and evaluation of a distance-based supervised learning algorithm, K-Nearest Neighbors (KNN), on the Breast Cancer dataset from `scikit-learn`[cite: 5]. The preprocessing pipeline verifies missing values, introduces and one-hot encodes a synthetic categorical feature (`sample_type`), and standardizes all features via `StandardScaler` prior to an 80/20 stratified train-test split[cite: 5]. Multiple `KNeighborsClassifier` models are trained across odd neighbor counts ($K \in \{3, 5, 7\}$) and evaluated using Accuracy, Precision, Recall, and F1-Score[cite: 5]. Finally, a broader sweep across $K = 1$ to $25$ is plotted to examine the bias-variance trade-off and determine optimal neighborhood sizing[cite: 5].

## Introduction
K-Nearest Neighbors (KNN) is a non-parametric, instance-based supervised learning algorithm that classifies new observations based on the majority label among their $K$ closest training samples in feature space[cite: 5]. Because KNN relies directly on distance metrics such as Euclidean distance, features on larger numerical scales can disproportionately dominate distance computations; consequently, standardizing numerical variables and properly encoding categorical attributes are essential preprocessing steps[cite: 5].

In this practical exercise, KNN classification is applied to the Breast Cancer dataset (`569` instances across `30` original diagnostic features, expanded to `32` features after one-hot encoding)[cite: 5]. By comparing odd values of $K$ to avoid voting ties and tracking training versus testing accuracy across $K \in [1, 25]$, this lab illustrates how small $K$ values risk overfitting local noise while moderate $K$ values improve generalization on unseen test data[cite: 5].

## Conclusion
In this lab, a complete preprocessing and KNN classification workflow was successfully implemented and evaluated on the Breast Cancer dataset[cite: 5]. Among the initial odd neighbor configurations, $K = 3$ achieved the highest F1-score (**0.9589**) and recall (**97.22%**) at **94.74%** test accuracy, while $K = 5$ matched **94.74%** accuracy with balanced precision and recall (**95.83%** each)[cite: 5]. Extending the evaluation across $K = 1$ to $25$ revealed that test accuracy peaked at **96.49%** for $K = 15$ (as well as $K = 21, 23, 25$), confirming that selecting an appropriate neighborhood size effectively balances model variance and maximizes classification accuracy[cite: 5].
