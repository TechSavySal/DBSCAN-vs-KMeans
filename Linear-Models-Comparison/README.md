# Linear Models Comparison using Scikit-Learn

## Project Objective

This project demonstrates the implementation and comparison of Linear Models for both Regression and Binary Classification using Scikit-Learn.

It compares the performance of Linear Regression and its regularized variants (Ridge, Lasso, and ElasticNet) on a regression problem, and implements Logistic Regression for binary classification. The project also includes model evaluation, visualization, and model persistence using Joblib.

## Algorithms

### Regression

- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet Regression

### Classification

- Logistic Regression


## Datasets

### Regression

**California Housing Dataset**

Predicts the median house value based on housing characteristics such as income, house age, average rooms, latitude, longitude, and more.

### Classification

Breast Cancer Wisconsin Dataset

Predicts whether a tumor is Benign or Malignant based on diagnostic measurements.


## Evaluation Metrics

### Regression

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Classification

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

---

## Visualizations

The project includes the following visualizations:

- Actual vs Predicted Scatter Plot
- Raw Coefficient Comparison
- Absolute Coefficient Comparison
- Confusion Matrix
- ROC Curve

---

## Results

### Regression Models Comparison

| Model | Metrics |
|-------|---------|
| Linear Regression | MAE, MSE, RMSE, R² |
| Ridge Regression | MAE, MSE, RMSE, R² |
| Lasso Regression | MAE, MSE, RMSE, R² |
| ElasticNet Regression | MAE, MSE, RMSE, R² |

### Classification Model

| Model | Metrics |
|-------|---------|
| Logistic Regression | Accuracy, Precision, Recall, F1 Score, ROC-AUC |

## Project Structure

Linear-Models-Comparison
│
├── data
├── images
├── models
│   ├── best_regression_model.pkl
│   └── best_classification_model.pkl
├── results
│   ├── regression_results.csv
│   └── classification_results.csv
├── src
│   ├── train_regression.py
│   ├── train_classification.py
│   ├── predict.py
│   ├── evaluate.py
│   └── visualize.py
├── README.md
├── requirements.txt
└── .gitignore

## Saved Models

The trained models are saved using Joblib for future predictions.

- `best_regression_model.pkl`
- `best_classification_model.pkl`

## How to Run

bash
pip install -r requirements.txt

python src/train_regression.py

python src/train_classification.py

python src/predict.py

## Technologies Used

- Python
- Scikit-Learn
- NumPy
- Pandas
- Matplotlib
- Joblib

---

## Conclusion

### Best Regression Model

The project compares **Linear Regression**, **Ridge**, **Lasso**, and **ElasticNet** using MAE, MSE, RMSE, and R² Score to identify the model that provides the best predictive performance on the California Housing dataset.

### Best Classification Model

**Logistic Regression** is evaluated on the Breast Cancer Wisconsin dataset using Accuracy, Precision, Recall, F1 Score, ROC-AUC Score, and the Confusion Matrix, demonstrating strong performance for binary classification.

---

## Author

**Salman Ahmad**