# Machine Learning (Practical) — Lab #09: Naïve Bayes Classifier (Gaussian Naïve Bayes)

**Student Information:**
* **Name:** Noman Ali (24F-AI-202)
* **Course:** Machine Learning (Practical) [AI-3202]
* **Department:** BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F)
* **Institution:** Dawood University of Engineering & Technology (DUET), Karachi
* **Instructor:** Engr. Hamza Farooqui

---

## Objective
To implement and evaluate a Gaussian Naïve Bayes classifier for multi-class classification on the Iris dataset, covering data inspection, train-test splitting, model training, performance evaluation, and inference on unseen input samples[cite: 6].

## Abstract
This lab demonstrates the implementation and evaluation of a probabilistic supervised learning classifier, Gaussian Naïve Bayes (`GaussianNB`), on the classic Iris dataset from `scikit-learn`[cite: 6]. After verifying the absence of missing values across all 150 instances and 4 continuous morphological features, the dataset is partitioned into an 80% training set and a 20% stratified test set[cite: 6]. A `GaussianNB` model is trained on the continuous flower measurements and evaluated on the test split using Accuracy, a Confusion Matrix, and a multi-class Classification Report across *setosa*, *versicolor*, and *virginica* classes[cite: 6]. Finally, the trained classifier is tested on a new feature observation to verify real-time class prediction[cite: 6].

## Introduction
Naïve Bayes classifiers are a family of probabilistic supervised learning algorithms based on Bayes' Theorem, operating under the conditional independence assumption that each feature contributes independently to the probability of a target class[cite: 6]. When dealing with continuous numerical attributes, Gaussian Naïve Bayes (`GaussianNB`) models the likelihood of features within each class as following a normal (Gaussian) distribution parameterized by the class-specific mean and variance[cite: 6].

In this practical exercise, `GaussianNB` is applied to the Iris dataset (`150` samples across `4` continuous features: sepal length, sepal width, petal length, and petal width) to classify flowers into three distinct species (`0`: *setosa*, `1`: *versicolor*, `2`: *virginica*)[cite: 6]. Because the dataset contains balanced classes and continuous measurements, stratified partitioning (`120` training samples and `30` test samples) ensures equitable class representation during training and evaluation[cite: 6].

## Conclusion
In this lab, a Gaussian Naïve Bayes classification pipeline was successfully developed, evaluated, and tested on the Iris dataset[cite: 6]. The trained `GaussianNB` model achieved an overall test accuracy of **96.67%** (correctly classifying 29 out of 30 unseen test samples, with only a single *versicolor* sample misclassified as *virginica*)[cite: 6]. Precision, recall, and F1-scores reached **1.00** for *setosa* and **0.95** F1-score for both *versicolor* and *virginica*, and the model accurately predicted the *setosa* class on new sample input (`[5.1, 3.5, 1.4, 0.2]`)[cite: 6]. These results confirm that Gaussian Naïve Bayes provides a fast, effective, and highly accurate probabilistic baseline for continuous multi-class classification tasks[cite: 6].
