# DBSCAN vs K-Means Clustering

A comparative machine learning project that evaluates **DBSCAN** and **K-Means** clustering algorithms on the **Iris dataset**.

The project explores how different clustering algorithms identify groups in unlabeled data and compares their performance using the **Silhouette Score**, while also analyzing important hyperparameters such as `eps` for DBSCAN and `k` for K-Means.

---

## 📌 Project Overview

Clustering is an **unsupervised machine learning** technique used to discover natural groups within data without using predefined target labels.

In this project, two popular clustering algorithms are compared:

- **K-Means Clustering**
- **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**

The Iris dataset is used as the input dataset. The features are standardized before clustering, and **PCA (Principal Component Analysis)** is used to reduce the four-dimensional feature space to two dimensions for visualization.

The main objective is to understand:

- How K-Means and DBSCAN work
- How to select suitable hyperparameters
- How clustering performance can be evaluated
- How density-based clustering differs from centroid-based clustering
- How noise/outliers are handled by DBSCAN

---

## 📊 Dataset

The project uses the built-in **Iris dataset** provided by Scikit-learn.

The dataset contains:

- **150 samples**
- **4 numerical features**
- **3 known species**

### Features

| Feature | Description |
|---|---|
| Sepal Length | Length of the sepal |
| Sepal Width | Width of the sepal |
| Petal Length | Length of the petal |
| Petal Width | Width of the petal |

The original species labels are not used during clustering because both algorithms are **unsupervised learning algorithms**.

---

## ⚙️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

### Scikit-learn components

- `KMeans`
- `DBSCAN`
- `NearestNeighbors`
- `StandardScaler`
- `PCA`
- `load_iris`
- `silhouette_score`

---

## 🔄 Project Workflow

```text
Iris Dataset
     │
     ▼
Feature Extraction
     │
     ▼
StandardScaler
     │
     ▼
Scaled Features
     │
     ├──────────────────────┐
     ▼                      ▼
  K-Means                 DBSCAN
     │                      │
     │                      ├── K-Distance Graph
     │                      │
     │                      └── Search for best eps
     │
     ├── Search for best k
     │
     └──────────────────────┐
                            ▼
                    Silhouette Score
                            │
                            ▼
                       Comparison
                            │
                            ▼
                           PCA
                            │
                            ▼
                    2D Cluster Visualization