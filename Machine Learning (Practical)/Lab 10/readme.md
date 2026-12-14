# Lab 10: Machine Learning (Practical) — Mall Customer Segmentation (K-Means Clustering)

**Student Information:**
- **Name:** Noman (24F-AI-202)
- **Course:** Machine Learning (Practical) [AI-3202]
- **Department:** BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F)
- **Institution:** Dawood University of Engineering & Technology (DUET), Karachi
- **Instructor:** Engr. Hamza Farooqui

---

## Objective
To implement and evaluate an unsupervised K-Means clustering pipeline for customer segmentation on the Mall Customers dataset, covering data inspection, feature scaling, optimal cluster selection using the Elbow Method, 2D and 3D model training, and cluster visualization.

## Abstract
This lab demonstrates the implementation and analysis of an unsupervised partitioning algorithm, K-Means Clustering (`KMeans`), on the Mall Customer Segmentation dataset (`Mall_Customers.csv`). After verifying data integrity across all 200 customer records and 5 attributes with zero missing values, numerical features are standardized using `StandardScaler` across both 2D (`Annual Income`, `Spending Score`) and 3D (`Age`, `Annual Income`, `Spending Score`) feature spaces. Using the Elbow Method over $K = 1$ to $10$, an optimal cluster count of $K = 5$ is identified. Finally, `KMeans` models are fitted to both scaled feature sets, and the resulting customer segments along with their centroids are visualized in 2D and 3D scatter plots to interpret distinct purchasing behaviors.

## Introduction
Clustering is a fundamental unsupervised machine learning technique used to group unlabeled observations into homogeneous clusters based on feature similarity. K-Means clustering partitions a dataset into $K$ distinct, non-overlapping clusters by iteratively assigning each data point to its nearest centroid and updating centroid positions to minimize Within-Cluster Sum of Squares (WCSS / inertia). Because K-Means relies on Euclidean distance, feature standardization is essential to ensure all variables contribute equally regardless of their original measurement scales.

In this practical exercise, K-Means clustering is applied to the Mall Customer Segmentation dataset (`200` records across `CustomerID`, `Genre`, `Age`, `Annual Income (k$)`, and `Spending Score (1-100)`). By evaluating WCSS across candidate values of $K$ from $1$ to $10$, the Elbow Method determines the optimal trade-off between cluster compactness and model simplicity at $K = 5$, enabling clear segmentation of customers across income, spending behavior, and age demographics.

## Conclusion
In this lab, an end-to-end K-Means customer segmentation pipeline was successfully implemented, analyzed, and visualized on the Mall Customers dataset. The Elbow Method confirmed **$K = 5$** as the optimal number of clusters, partitioning the 200 customers in the 2D feature space into five distinct behavioral segments: **Segment 0** (81 standard/average customers), **Segment 1** (39 high-income, high-spending VIP customers), **Segment 3** (35 high-income, low-spending savers), **Segment 4** (23 low-income, low-spending budget customers), and **Segment 2** (22 low-income, high-spending customers). Both the 2D and 3D cluster visualizations clearly separated these customer groups around their respective centroids, demonstrating that K-Means clustering provides an effective and interpretable framework for data-driven customer profiling and targeted marketing strategies.
