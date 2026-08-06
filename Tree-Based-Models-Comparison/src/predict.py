import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.datasets import load_breast_cancer
BC_data=load_breast_cancer()
X=BC_data.data
y=BC_data.target
X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)

model = joblib.load("models/best_model.pkl")
prediction = model.predict(X_test)
print(prediction)
Accuracy=accuracy_score(y_test,prediction)
print("Accuracy:",Accuracy)
print(confusion_matrix(y_test,prediction))
print(classification_report(y_test,prediction))

