# Lab 11: Machine Learning (Practical) — Hierarchical Agglomerative Clustering (HAC) on Iris Dataset

**Student Information:**
- **Name:** Noman (24F-AI-202)
- **Course:** Machine Learning (Practical) [AI-3202]
- **Department:** BS Artificial Intelligence (5th Semester, 3rd Year, Batch 2024-F)
- **Institution:** Dawood University of Engineering & Technology (DUET), Karachi
- **Instructor:** Engr. Hamza Farooqui

---

## Objective
To implement and evaluate an unsupervised Hierarchical Agglomerative Clustering (HAC) pipeline on the Iris dataset, covering exploratory data analysis, feature standardization, dendrogram construction, cluster assignment using Ward linkage, 2D visualization, and comparative performance evaluation across multiple linkage criteria.

## Abstract
This lab demonstrates the implementation and analysis of a bottom-up unsupervised clustering algorithm, Hierarchical Agglomerative Clustering (`AgglomerativeClustering`), on the classic Iris dataset (`150` samples, `4` morphological features). After verifying data completeness with zero missing values, features are standardized using `StandardScaler` to ensure uniform distance scaling. A truncated hierarchical dendrogram generated via Ward linkage (`scipy.cluster.hierarchy.linkage`) reveals an optimal cut threshold at Euclidean distance $y = 10$, identifying $K = 3$ distinct clusters. Finally, `AgglomerativeClustering` is fitted to partition the dataset, visualized in a 2D feature space, and quantitatively evaluated against ground-truth species labels using the Adjusted Rand Index (ARI) across Ward, Complete, Average, and Single linkage methods.

## Introduction
Hierarchical Agglomerative Clustering (HAC) is a bottom-up unsupervised machine learning algorithm that initially treats each observation as an individual singleton cluster and iteratively merges the closest pairs of clusters until all data points belong to a single root hierarchy. Unlike partitioning algorithms such as K-Means, HAC does not require pre-specifying the number of clusters prior to constructing the hierarchy and produces a tree-based representation—a dendrogram—that illustrates nested cluster relationships across distance thresholds. Because linkage distances depend on pairwise Euclidean metrics, feature standardization is critical to prevent variables with larger numeric ranges from dominating cluster formation.

In this practical exercise, HAC is applied to the Iris dataset (`150` samples across `Sepal Length`, `Sepal Width`, `Petal Length`, and `Petal Width`). By inspecting the Ward linkage dendrogram and comparing clustering accuracy via Adjusted Rand Index across four linkage strategies (`ward`, `complete`, `average`, and `single`), this workflow evaluates how linkage selection affects cluster compactness and species separability.

## Conclusion
In this lab, an end-to-end Hierarchical Agglomerative Clustering pipeline was successfully implemented, visualized, and evaluated on the Iris dataset. Cutting the Ward linkage dendrogram at Euclidean distance $y = 10$ confirmed **$K = 3$** natural clusters, partitioning the 150 samples into **Cluster 0** (`71` samples), **Cluster 1** (`49` samples), and **Cluster 2** (`30` samples). Comparative evaluation using the Adjusted Rand Index demonstrated that **Ward linkage achieved the highest clustering alignment (`ARI = 0.6153`)**, outperforming Complete (`0.5726`), Average (`0.5621`), and Single (`0.5584`) linkages, while cross-tabulation confirmed near-perfect isolation of Class `0` (`49/50` samples) into Cluster `1`.
