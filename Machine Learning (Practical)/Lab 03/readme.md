# Machine Learning (Practical) [AI-3202] — Lab # 04: Decision Tree Classifier

| Attribute | Details |
| :--- | :--- |
| **Student Name** | Noman Ali |
| **Roll Number** | `24F-AI-202` |
| **Course** | Machine Learning (Practical) [AI-3202] |
| **Department** | BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F) |
| **Institution** | Dawood University of Engineering & Technology (DUET), Karachi |
| **Instructor** | Engr. Hamza Farooqui |

---

## Abstract

Decision Trees are non-parametric supervised learning models capable of learning interpretable decision rules by recursively partitioning feature spaces based on impurity reduction. This repository implements a complete Decision Tree classification pipeline applied to the Scikit-Learn Iris dataset (150 samples across 4 morphological features and 3 species). The workflow covers exploratory data analysis, stratified 70/30 data partitioning, baseline model evaluation, and systematic hyperparameter tuning across splitting criteria (`gini` vs. `entropy`), tree depth (`max_depth`), and split thresholds (`min_samples_split`) to analyze overfitting and underfitting behavior.

---

## Objectives

* Understand and implement a Decision Tree Classifier for multi-class classification tasks.
* Perform Exploratory Data Analysis (EDA) using feature histograms, species-colored pair plots, and correlation heatmaps.
* Partition the dataset into stratified training (70%) and testing (30%) subsets (`random_state=42`).
* Evaluate baseline classification performance using Accuracy Score, Confusion Matrix, and Classification Report.
* Experiment with `criterion`, `max_depth`, and `min_samples_split` to compare generalization, overfitting, and underfitting.

---

## Implementation Workflow

1. **Dataset Loading & EDA:** Loaded the Iris dataset (`(150, 6)` including `target` and `species` columns), verified zero null values, and visualized feature distributions, pairwise species separation, and feature correlations (`petal length` and `petal width` show a strong positive correlation of `0.96`).
2. **Data Preprocessing:** Split the 4 input features and target labels into 105 training samples (70%) and 45 testing samples (30%) using stratified sampling (`random_state=42`).
3. **Baseline Model & Evaluation:** Trained an unconstrained `DecisionTreeClassifier(random_state=42)` using Gini impurity, achieving a test accuracy of **93.33%**, with 100% precision/recall on `setosa` and `virginica` recall of `1.00`.
4. **Hyperparameter Experimentation:** Compared multiple parameter configurations to observe bias-variance trade-offs:

| Criterion | `max_depth` | `min_samples_split` | Train Accuracy | Test Accuracy | Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gini` | `None` | `2` | `100.0%` | `93.3%` | Overfitting (100% train, lower test) |
| `entropy` | `None` | `2` | `100.0%` | `88.9%` | Overfitting (100% train, lower test) |
| `gini` | `3` | `2` | `98.1%` | `97.8%` | Good fit (balanced) |
| `gini` | `1` | `2` | `66.7%` | `66.7%` | Underfitting (low train, low test) |
| `gini` | `None` | `10` | `98.1%` | `93.3%` | Good fit (balanced) |

---

## Conclusion

Unconstrained Decision Trees memorized the training set (`100.0%` training accuracy) and suffered mild overfitting on unseen samples (`93.3%` with Gini and `88.9%` with Entropy). Applying pre-pruning by restricting `max_depth=3` prevented overfitting and achieved the highest generalization accuracy of **97.8%** on the test split, whereas limiting `max_depth=1` resulted in severe underfitting (`66.7%`).

---

## Getting Started

### Prerequisites
```bash
pip install pandas matplotlib seaborn scikit-learn jupyter
