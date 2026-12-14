# Machine Learning (Practical) — Lab #05: Random Forest & Decision Tree Classifier

**Student Information:**
* **Name:** Noman Ali (24F-AI-202)
* **Course:** Machine Learning (Practical) [AI-3202]
* **Department:** BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F)
* **Institution:** Dawood University of Engineering & Technology (DUET), Karachi
* **Instructor:** Engr. Hamza Farooqui[cite: 2]

---

## Objective
To implement and evaluate a Random Forest Classifier for binary classification on the Breast Cancer Wisconsin dataset, visualize its confusion matrix, and benchmark its predictive performance against a single Decision Tree Classifier[cite: 2].

## Abstract
This lab demonstrates the implementation and comparative evaluation of ensemble learning using a Random Forest Classifier versus a single Decision Tree Classifier on the Breast Cancer dataset from `scikit-learn`[cite: 2]. After inspecting the dataset for missing values and partitioning it into a 70% training set and a 30% stratified test set, an ensemble of 100 decision trees (`RandomForestClassifier`) is trained and evaluated using Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix[cite: 2]. Finally, a baseline `DecisionTreeClassifier` is trained on the identical data split, confirming that ensemble aggregation yields superior generalization and higher classification metrics across the board[cite: 2].

## Introduction
Tree-based supervised learning algorithms partition feature space into rectangular regions to make classification decisions[cite: 2]. While a single Decision Tree is intuitive and interpretable, unpruned trees are prone to high variance and overfitting on training data[cite: 2]. Random Forest addresses this limitation through bootstrap aggregating (bagging) and random feature subsampling, combining the predictions of multiple decorrelated decision trees to improve stability and accuracy[cite: 2].

In this practical session, both models are applied to the Breast Cancer dataset (`569` samples across `30` numeric features) to distinguish between malignant (`0`) and benign (`1`) tumors[cite: 2]. By evaluating both classifiers on the same stratified test partition (`171` samples), this lab directly illustrates the performance gains achieved by ensemble methods over individual base learners[cite: 2].

## Conclusion
In this lab, both a Random Forest Classifier and a baseline Decision Tree Classifier were successfully trained and evaluated on the Breast Cancer dataset[cite: 2]. The Random Forest model (with `100` estimators) achieved an accuracy of **93.57%**, precision of **94.44%**, recall of **95.33%**, and an F1-score of **94.88%**, outperforming the single Decision Tree baseline (**91.81%** accuracy and **93.46%** across precision, recall, and F1-score)[cite: 2]. These results confirm that combining multiple decision trees effectively reduces variance and improves classification performance on unseen diagnostic data[cite: 2].
