# Tree-Based Machine Learning Models Comparison

# Project Overview

This project compares the performance of eight popular Tree-Based Machine Learning algorithms on the Breast Cancer Wisconsin dataset. Each model is trained, evaluated, and compared using multiple performance metrics to determine the best-performing classifier.

# Features

 Compare 8 Tree-Based Models
 Train and evaluate each model
 Compare Accuracy, Precision, Recall, and F1 Score
 Measure training time
 Visualize model performance using bar charts
 Compare feature importance using a heatmap
 Display confusion matrix for the best model
 Save and reload the best trained model

# Models Used

 Decision Tree
 Random Forest
 Extra Trees
 AdaBoost
 Gradient Boosting
 XGBoost
 LightGBM
 CatBoost

# Technologies

 Python
 Scikit-learn
 XGBoost
 LightGBM
 CatBoost
 Pandas
 NumPy
 Matplotlib
 Seaborn
 Joblib

# Dataset

- Breast Cancer Wisconsin Dataset
- 569 Samples
- 30 Input Features
- Binary Classification (Malignant / Benign)

# Evaluation Metrics

 Accuracy
 Precision
 Recall
 F1 Score
 Training Time
 Confusion Matrix
 Feature Importance

# Visualizations

 Accuracy Comparison Bar Chart
 Training Time Comparison Bar Chart
 Feature Importance Heatmap
 Confusion Matrix of the Best Model

# Results

Best Model : Extra Trees Classifier

Accuracy : 97.37%

Precision : 97.37%

Recall : 97.37%

F1 Score : 97.36%

# How to Run

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py
```

# Project Structure

```
Tree-Based-Models-Comparison/
│
├── data/
├── images/
├── models/
├── notebooks/
├── src/
│   ├── train.py
│   ├── predict.py
│   └── evaluate.py
├── requirements.txt
├── README.md
└── LICENSE
```

# Future Improvements

 Add Hyperparameter Tuning using GridSearchCV or Optuna

 Perform Cross Validation

 Deploy the best model using Flask or Streamlit

 Test on additional datasets

# Author

Salman Ahmad