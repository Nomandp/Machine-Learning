# Machine Learning (Practical) [AI-3202] — Lab # 01: Data Preprocessing

| Attribute | Details |
|---|---|
| **Student Name** | Noman Ali |
| **Roll Number** | `24F-AI-202` |
| **Course** | Machine Learning (Practical) [AI-3202] |
| **Department** | BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F) |
| **Institution** | Dawood University of Engineering & Technology (DUET), Karachi |
| **Instructor** | Engr. Hamza Farooqui |

## Abstract

Data preprocessing is an essential step in machine learning that transforms raw and inconsistent data into a clean and structured format suitable for predictive modeling.

This lab demonstrates an end-to-end data preprocessing workflow using the Titanic dataset (`Train.csv`). It covers missing value handling through mean imputation and row deletion, categorical data encoding using binary mapping and One-Hot Encoding, feature standardization using `StandardScaler`, and splitting the dataset into training and testing subsets.

## Objectives

- Inspect the Titanic dataset and identify missing values.
- Handle missing values in the `Age` and `Embarked` columns.
- Encode categorical attributes (`Sex` and `Embarked`) into numerical formats.
- Standardize selected features (`Age`, `Fare`, `Sex`, `Pclass`) using Z-score standardization.
- Split the processed dataset into 80% training data and 20% testing data.

## Dataset

**Dataset Name:** Titanic Dataset  
**File Name:** `Train.csv`

The dataset contains passenger information, including age, gender, passenger class, fare, embarkation point, and survival status.

## Implementation Workflow

### 1. Dataset Cleaning
- Loaded and inspected the Titanic dataset.
- Checked the first 10 records and identified missing values across 12 columns.
- Filled 177 missing values in the `Age` column using mean imputation.
- Removed 2 rows containing missing values in the `Embarked` column.

### 2. Categorical Encoding
- Converted the `Sex` column into binary integers:
  - `0` = Male
  - `1` = Female
- Applied One-Hot Encoding using `pd.get_dummies()` to the `Embarked` column.

### 3. Feature Scaling and Splitting
- Selected `Age`, `Fare`, `Sex`, and `Pclass` as input features (X).
- Selected `Survived` as the target variable (y).
- Applied `StandardScaler` for Z-score standardization.
- Split the dataset into:
  - 80% Training Data
  - 20% Testing Data
- Used `random_state=42` for reproducibility.

## Technologies and Libraries

- Python
- Jupyter Notebook
- Pandas
- Scikit-Learn

## Conclusion

Through this lab, the raw Titanic dataset was successfully cleaned and transformed into a structured numerical format suitable for supervised machine learning. Missing values were handled, categorical variables were encoded, and selected features were standardized using `StandardScaler`. Finally, the dataset was divided into training and testing subsets for future machine learning model development.

## Getting Started

### Prerequisites

Install the required Python libraries:

```bash
pip install pandas scikit-learn jupyter
```

### Run Jupyter Notebook

```bash
jupyter notebook
```

Open the Lab 01 notebook and execute the cells step by step.

## Author

**Noman Ali**  
Roll Number: `24F-AI-202`  
BS Artificial Intelligence  
Dawood University of Engineering & Technology (DUET), Karachi

**GitHub:** [@Nomandp](https://github.com/Nomandp)

---

*Machine Learning (Practical) [AI-3202] — Lab 01*
