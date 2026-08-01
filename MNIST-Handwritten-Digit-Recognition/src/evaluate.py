import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()
x_train=x_train/255
x_test=x_test/255

model=load_model("MNIST-Handwritten-Digit-Recognition/models/mnist_model.keras")

test_loss,test_accuracy=model.evaluate(x_test,y_test,verbose=1)

print(f"Test Loss:{test_loss} | Test Accuracy:{test_accuracy}")

predictions=model.predict(x_test)
print(predictions.shape)
predicted_class=np.argmax(predictions,axis=1)
print(predicted_class[:5])

cm=confusion_matrix(y_test,predicted_class)
cr=classification_report(y_test,predicted_class)
print(f"CM:\n{cm}")
print(f"CR:{cr}")

wrong=np.where(predicted_class!=y_test)[0]
print(f"Wrong Predictions:{len(wrong)}")

i=wrong[0]
print(i)
plt.imshow(x_test[i],cmap="gray")
plt.title(f"True:{y_test[i]} | Predicted:{predicted_class[i]}")
plt.axis("off")
plt.show()
