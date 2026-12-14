# Machine Learning (Practical) [AI-3202] — Lab # 02: Simple and Multiple Linear Regression

| Attribute | Details |
|---|---|
| **Student Name** | Noman Ali |
| **Roll Number** | `24F-AI-202` |
| **Course** | Machine Learning (Practical) [AI-3202] |
| **Department** | BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F) |
| **Institution** | Dawood University of Engineering & Technology (DUET), Karachi |
| **Instructor** | Engr. Hamza Farooqui |

## Abstract

Linear Regression is a fundamental supervised machine learning algorithm used to predict continuous numerical values based on input features.

This lab demonstrates Simple and Multiple Linear Regression using the built-in Scikit-Learn Diabetes dataset, containing 442 records and 10 baseline physiological features. The first phase implements Simple Linear Regression using Body Mass Index (`bmi`) as a single predictor. The second phase extends the model to Multiple Linear Regression using all 10 available features.

The implementation also includes data visualization, correlation analysis, model evaluation, and residual diagnostics to understand and compare regression performance.

## Objectives

- Load and inspect the Scikit-Learn Diabetes dataset.
- Analyze the relationship between Body Mass Index (`bmi`) and disease progression.
- Implement Simple Linear Regression using a single predictor.
- Implement Multiple Linear Regression using all 10 physiological features.
- Split the dataset into 80% training and 20% testing data using `random_state=42`.
- Evaluate model performance using MSE, RMSE, and R² scores.
- Visualize relationships using scatter plots, correlation heatmaps, and pair plots.
- Analyze prediction errors through residual plots.

## Dataset

**Dataset Name:** Scikit-Learn Diabetes Dataset

**Dataset Source:** `sklearn.datasets.load_diabetes()`

The dataset contains:
- 442 records.
- 10 baseline physiological features.
- A continuous target representing quantitative disease progression.

**Features:**
- `age`
- `sex`
- `bmi`
- `bp`
- `s1`, `s2`, `s3`, `s4`, `s5`, `s6`

## Implementation Workflow

### 1. Simple Linear Regression

- Loaded the Diabetes dataset using Scikit-Learn.
- Selected `bmi` as the single input feature (X).
- Selected disease progression as the target variable (y).
- Visualized the relationship using a scatter plot.
- Split the dataset into 80% training and 20% testing data.
- Trained a `LinearRegression()` model.
- Visualized the regression line.
- Evaluated the model using MSE and R² score.

**Simple Linear Regression Results:**

| Metric | Result |
|---|---:|
| Pearson Correlation (r) | 0.5865 |
| Mean Squared Error (MSE) | 4061.83 |
| R² Score | 0.2334 |

### 2. Multiple Linear Regression

- Used all 10 baseline physiological features as input variables.
- Implemented Multiple Linear Regression using `LinearRegression()`.
- Generated correlation heatmaps to examine feature relationships.
- Created pair plots for selected features (`bmi`, `bp`, `s5`, and `target`).
- Compared actual and predicted values using scatter plots.
- Analyzed prediction errors using residual plots.
- Evaluated model performance using:
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
  - R² Score

**Multiple Linear Regression Formula:**

\[
y = \beta_0 + \beta_1x_1 + \beta_2x_2 + \cdots + \beta_{10}x_{10}
\]

## Technologies and Libraries

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-Learn

## Conclusion

In this lab, Simple and Multiple Linear Regression were successfully implemented using the Scikit-Learn Diabetes dataset.

Simple Linear Regression showed a moderate positive relationship between BMI and disease progression, with a Pearson correlation of 0.5865 and an R² score of 0.2334. This indicates that BMI alone explains a limited portion of the variation in the target variable.

Multiple Linear Regression extended the analysis by incorporating all 10 physiological features, providing a more comprehensive approach to prediction. Visualization techniques and residual analysis helped evaluate model behavior and understand prediction errors.

Overall, this lab provided practical experience in regression modeling, data visualization, and performance evaluation.

## Getting Started

### Prerequisites

Install the required Python libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Run Jupyter Notebook

```bash
jupyter notebook
```

Open the Lab 02 notebook and execute the cells step by step.

## Author

**Noman Ali**  
Roll Number: `24F-AI-202`  
BS Artificial Intelligence  
Dawood University of Engineering & Technology (DUET), Karachi

**GitHub:** [@Nomandp](https://github.com/Nomandp)

---

*Machine Learning (Practical) [AI-3202] — Lab 02*
