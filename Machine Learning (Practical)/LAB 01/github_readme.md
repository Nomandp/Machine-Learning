# Machine Learning (Practical) [AI-3202]

A collection of hands-on Machine Learning practical lab implementations and reports developed as part of the **BS Artificial Intelligence** curriculum at **Dawood University of Engineering & Technology (DUET), Karachi**.

---

## Student & Course Information

| Attribute | Details |
| :--- | :--- |
| **Student Name** | Noman Ali |
| **Roll Number** | 24F-AI-202 |
| **Course** | Machine Learning (Practical) [AI-3202] |
| **Department** | BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F) |
| **Institution** | Dawood University of Engineering & Technology (DUET), Karachi |
| **Instructor** | Engr. Hamza Farooqui |

---

## Labs Overview

### Lab # 01: Data Preprocessing (`Titanic Dataset`)
* **Objective:** Transform raw, inconsistent passenger records (`Train.csv`) into a standardized numerical matrix suitable for supervised learning.
* **Key Tasks:**
  * **Dataset Cleaning:** Inspected initial records and null counts across 12 columns; imputed missing `Age` values (177 entries) using column mean and dropped rows with missing `Embarked` values (2 entries).
  * **Categorical Encoding:** Mapped `Sex` to binary integers (`0` for male, `1` for female) and applied One-Hot Encoding (`pd.get_dummies`) to `Embarked`.
  * **Feature Scaling & Splitting:** Selected `Age`, `Fare`, `Sex`, and `Pclass` as input features ($X$) and `Survived` as the target ($y$), standardized $X$ using `StandardScaler`, and performed an 80/20 train-test split (`random_state=42`).

---

### Lab # 02: Simple and Multiple Linear Regression (`Diabetes Dataset`)
* **Objective:** Model continuous disease progression from physiological predictors using univariate and multivariate linear regression.
* **Key Tasks:**
  * **Simple Linear Regression:** Isolated Body Mass Index (`bmi`) as a single predictor ($y = mx + c$) on an 80/20 train-test split (`random_state=42`), achieving a Pearson correlation of $r = 0.5865$, $\text{MSE} = 4061.83$, and $R^2 = 0.2334$.
  * **Multivariate Linear Regression:** Expanded modeling across all 10 standardized baseline features (`age`, `sex`, `bmi`, `bp`, and `s1`–`s6`), incorporating correlation heatmaps, pair plots, Actual vs. Predicted scatter plots, residual diagnostics, MSE, RMSE, and $R^2$ evaluation.

---

### Lab # 03: Logistic Regression (`Breast Cancer Wisconsin Dataset`)
* **Objective:** Build and evaluate a binary classification pipeline to distinguish between malignant and benign tumors across 569 diagnostic records and 30 nuclear features.
* **Key Tasks:**
  * **Exploratory Data Analysis (EDA):** Verified zero missing values, plotted feature distributions, and inspected class balance (357 benign vs. 212 malignant cases).
  * **Data Preprocessing:** Partitioned features and target labels using an 80/20 train-test split (`random_state=42`) and applied Z-score standardization via `StandardScaler`.
  * **Model Implementation & Evaluation:** Trained `LogisticRegression(max_iter=1000)` and evaluated on the test set, achieving **97.37% accuracy** (111/114 correct predictions), a confusion matrix of `[[41, 2], [1, 70]]`, and strong Precision, Recall, and F1-scores (0.96 malignant, 0.98 benign).

---

## Tech Stack & Libraries

* **Language:** Python 3
* **Environment:** Jupyter Notebook / Google Colab
* **Libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install required dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```
   Open any `.ipynb` lab notebook and run all cells sequentially.