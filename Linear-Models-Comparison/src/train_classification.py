from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import joblib

data=load_breast_cancer()
X=data.data
y=data.target
print(X.shape)
print(y.shape)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=LogisticRegression()

model.fit(X_train,y_train)
predict_probabilties=model.predict_proba(X_test[:10])
prediction=model.predict(X_test)

print("Prediction of Probabilities:",predict_probabilties)
print("Model Coefficients",model.coef_)
print("Model Intercept",model.intercept_)

Accuracy=accuracy_score(y_test,prediction)
print("Accuracy:",Accuracy)
cr_dict=classification_report(y_test,prediction,output_dict=True)
cr=classification_report(y_test,prediction)
print("Classification Report:\n",cr)
cm=confusion_matrix(y_test,prediction)
print("Confusion Matrix:\n",cm)
print(f"Precision: {cr_dict['weighted avg']['precision']:.4f}")
print(f"Recall: {cr_dict['weighted avg']['recall']:.4f}")
print(f"F1-Score: {cr_dict['weighted avg']['f1-score']:.4f}")

joblib.dump(model,"models/best_classification_model.pkl")