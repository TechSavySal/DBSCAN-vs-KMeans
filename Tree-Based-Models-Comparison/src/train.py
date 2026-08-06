import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
BC_data=load_breast_cancer()
X=BC_data.data
y=BC_data.target
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

def visualize_Feature_Importance(results_df):
    heatmap_data=pd.DataFrame(
        results_df["Features Importance"].tolist(),
        index=results_df["Model"],
        columns=BC_data.feature_names
    )
    heatmap_data=heatmap_data.loc[heatmap_data.mean(axis=1).sort_values(ascending=False).index]
    top_features=heatmap_data.mean(axis=0).nlargest(15).index
    heatmap_data=heatmap_data.loc[:,top_features]
    plt.figure(figsize=(22,9))
    sns.heatmap(
         heatmap_data,
         cmap="YlGnBu",
         annot=True,
         fmt=".2f",
         linewidths=0.5
    )
    plt.title("Features Importance Comaprison")
    plt.xlabel("Models")
    plt.ylabel("Features")
    plt.xticks(rotation=20,ha="right")
    plt.yticks(rotation=0)
    plt.subplots_adjust(top=0.95)
    plt.tight_layout()
    plt.subplots_adjust(left=0.10)
    plt.show()

def visualize_Training_Time(results_df):
    width=0.3
    plt.figure(figsize=(13,6))
    colors = ["skyblue", "orange", "green", "red",
            "purple", "brown", "gold", "pink"
        ]
    bars=plt.bar(
        results_df["Model"],
        results_df["Training Time"],
        color=colors
        )
    for bar in bars:
        plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.002,
        f"{bar.get_height():.3f}",
        ha="center"
        )
    plt.xticks(rotation=20)
    plt.yscale("log")
    plt.ylabel("Training Time (seconds)")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.title("Training Time Comparison of Tree-Based Models")
    plt.tight_layout()
    plt.show()


def visualize_Accuracy(results_df):
    width=0.3
    plt.figure(figsize=(10,4))
    colors = [
        "skyblue", "orange", "green", "red",
        "purple", "brown", "gold", "pink"
    ]
    bars=plt.bar(
        results_df["Model"],
        results_df["Accuracy"],
        color=colors
    )
    for bar in bars:
        plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.002,
        f"{bar.get_height():.3f}",
        ha="center"
    )
    plt.xticks(rotation=20)
    plt.ylim(0.92, 0.98)
    plt.title("Accuracies of the models")
    plt.legend()
    plt.tight_layout()
    plt.show()

def classification_confusion_matrix_best_model(best_model,X_test,y_test):
    model=best_model["Classifier"]
    prediction=model.predict(X_test)
    print("Confusion Matrix for the best model:\n",confusion_matrix(y_test,prediction))
    print("Classification Report for the best model:\n",classification_report(y_test,prediction))

def evaluate_model(model):
    start=time.time()
    model.fit(X_train,y_train)
    end=time.time()
    training_time=end-start
    prediction=model.predict(X_test)
    accuracy=accuracy_score(y_test,prediction)
    cr=classification_report(y_test,prediction,output_dict=True)
    cm=confusion_matrix(y_test,prediction)
    precision=cr["weighted avg"]["precision"]
    recall=cr["weighted avg"]["recall"]
    f1=cr["weighted avg"]["f1-score"]
    importance=model.feature_importances_
    importance=importance/importance.sum()
    return accuracy,precision,recall,f1,training_time,importance,cm

names=[
        ("Decision Tree", DecisionTreeClassifier),
        ("Random Forest",RandomForestClassifier),
        ("Extra Trees",ExtraTreesClassifier),
        ("AdaBoost",AdaBoostClassifier),
        ("GradientBoost",GradientBoostingClassifier),
        ("XGBoost",XGBClassifier),
        ("LightGBM",LGBMClassifier),
        ("CatBoost",CatBoostClassifier)
     ]
results=[]
best_accuracy=0
best_classifier=None
for name,classifier in names:
    model= classifier()
    accuracy,precision,recall,f1,training_time,importance,cm=evaluate_model(model)
    if accuracy>best_accuracy:
        best_accuracy=accuracy
        best_classifier=model
    results.append({
        "Model":name,
        "Classifier": model,
        "Accuracy":accuracy,
        "Precision":precision,
        "Recall": recall,
        "F1 score": f1,
        "Training Time": training_time,
        "Features Importance": importance,
    })
results_df=pd.DataFrame(results)
print(results_df)
best_model=results_df.loc[results_df["Accuracy"].idxmax()]
print(best_model)
visualize_Accuracy(results_df)
visualize_Training_Time(results_df)
visualize_Feature_Importance(results_df)
classification_confusion_matrix_best_model(best_model,X_test,y_test)
joblib.dump(best_classifier,"models/best_model.pkl")
