# Machine Learning — Health Risk Classification (Diabetes Prediction)

**Student Information:**
* **Name:** Noman Ali (24F-AI-202)
* **Section:** A1
* **Subject:** Machine Learning
* **Department:** BS Artificial Intelligence
* **Institution:** Dawood University of Engineering & Technology (DUET), Karachi[cite: 4]

---

## Objective
To build, evaluate, and compare Decision Tree (unpruned and pruned) and Support Vector Machine (SVM) classifiers for diabetes health risk prediction, while analyzing data preprocessing effects, model overfitting, and generalization trade-offs[cite: 4].

## Abstract
This report presents a comparative machine learning workflow for binary health risk classification using the Pima Indians Diabetes dataset (`diabetes.csv`)[cite: 4]. Preprocessing steps include replacing biologically implausible zero values in clinical attributes (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`) with `NaN`, applying median imputation via `SimpleImputer` after an 80/20 stratified train-test split, and standardizing numerical features using `StandardScaler`[cite: 4]. Both unpruned and depth-constrained (`max_depth=4`) `DecisionTreeClassifier` models are trained alongside an RBF-kernel `SVC` model[cite: 4]. Model evaluation using training versus testing accuracy, classification reports, and a confusion matrix demonstrates how tree pruning mitigates severe overfitting and aligns Decision Tree generalization performance with that of an RBF Support Vector Machine[cite: 4].

## Introduction
Accurate clinical risk classification requires robust data cleaning and careful control over model complexity[cite: 4]. In medical datasets such as `diabetes.csv`, missing measurements are frequently encoded as zero values, which can distort statistical distributions and distance-based algorithms if left untreated[cite: 4]. Furthermore, different supervised learning paradigms handle decision boundaries and variance differently: unpruned Decision Trees recursively partition feature space until pure leaves are formed—often memorizing noise—whereas Support Vector Machines (SVMs) with Radial Basis Function (RBF) kernels construct smooth, maximum-margin boundaries in standardized feature space[cite: 4].

In this experiment, missing clinical values are imputed using training-set medians to prevent data leakage, and features are scaled to zero mean and unit variance prior to SVM training[cite: 4]. Comparing unpruned Decision Trees, pruned Decision Trees, and RBF SVMs on the same stratified test split (`154` samples) highlights the practical balance between training fit and unseen test accuracy[cite: 4].

## Conclusion
In this experiment, data imputation, feature scaling, and comparative classification were successfully performed on the diabetes dataset[cite: 4]. The unpruned Decision Tree exhibited clear overfitting, achieving **100.00%** training accuracy but dropping to **81.17%** on the test set; constraining tree complexity (`max_depth=4`, `min_samples_split=10`) reduced training accuracy to **90.55%** while increasing test accuracy to **83.77%**[cite: 4]. Similarly, the RBF-kernel SVM trained on standardized features achieved a balanced **89.58%** training accuracy and **83.77%** test accuracy (with a macro F1-score of **0.82** across both models)[cite: 4]. These findings confirm that addressing hidden missing values, standardizing features, and controlling model complexity are essential for achieving reliable generalization in clinical risk prediction[cite: 4].
