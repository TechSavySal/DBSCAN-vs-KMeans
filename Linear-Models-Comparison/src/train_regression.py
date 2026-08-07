from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

data=fetch_california_housing()
X=data.data
y=data.target

print(X.shape)
print(y.shape)
print(X[:5])

X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)

def compute_model(name,regressor):
    if name=="Linear Regression":
        model=regressor()
    elif name=="Ridge":
        model=regressor(alpha=1)
    elif name=="Lasso":
        model=regressor(alpha=0.1)
    else:
        model=regressor(alpha=0.1, l1_ratio=0.5)
    return model
def compute_metrics(y_test,prediction,model,name):
    MAE=mean_absolute_error(y_test,prediction)
    MSE=mean_squared_error(y_test,prediction)
    RMSE=root_mean_squared_error(y_test,prediction)
    R_2=r2_score(y_test,prediction)
    print(f"Model Coefficients of {name}:{np.round(model.coef_,4)}")
    print(f"Model Intercepts of {name}:{np.round(model.intercept_,4)}")
    return MSE,MAE,RMSE,R_2

#Create a model
names=[("Linear Regression",LinearRegression),
        ("Ridge",Ridge),
        ("Lasso",Lasso),
        ("ElasticNet",ElasticNet)
]
results=[]
coefficients={}
best_regressor=None
best_R2=float("-inf")
print("-ve inf:",best_R2)
for name,regressor in names:
    model=compute_model(name,regressor)
    model.fit(X_train,y_train)
    prediction=model.predict(X_test)
    MAE,MSE,RMSE,R2= compute_metrics(y_test,prediction,model,name)
    coefficients[name]=model.coef_
    results.append({
        "Model":name,
        "MAE":MAE,
        "MSE":MSE,
        "RMSE":RMSE,
        "R_2":R2
    })
    if R2>best_R2:
        best_R2=R2
        best_regressor=model
    
coef_df=pd.DataFrame({
        "Feature":data.feature_names,
        "Linear Regression": coefficients["Linear Regression"],
        "Ridge": coefficients["Ridge"],
        "Lasso": coefficients["Lasso"],
        "ElasticNet":coefficients["ElasticNet"]
})
df=pd.DataFrame(results)

print(df)
print("\n\n",coef_df)

coef_df["Importance"] = coef_df["Linear Regression"].abs()

coef_df = coef_df.sort_values("Importance", ascending=False)

coef_df.drop(columns="Importance").set_index("Feature").abs().plot(
    kind="bar",
    figsize=(14,6)
)

plt.title("Absolute Coefficient Comparison")
plt.ylabel("Absolute Coefficient Value")
plt.xticks(rotation=45,ha="right")
plt.tight_layout()
plt.show()

act_vs_pred=pd.DataFrame({
    "Actual":y_test,
    "Prediction":prediction
})

plt.figure(figsize=(10,6))
plt.scatter(y_test,prediction)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.plot(
    [y_test.min(),y_test.max()],
    [y_test.min(),y_test.max()],
    "r--"
)
plt.show()

print("Best Model R_2:",best_R2)
print("Best Regression Model:",best_regressor)

joblib.dump(best_regressor,"models/best_regression_model.pkl")


