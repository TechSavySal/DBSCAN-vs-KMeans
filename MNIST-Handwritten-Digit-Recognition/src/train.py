import tensorflow as tf
from tensorflow.keras.losses import SparseCategoricalCrossentropy
import numpy as np
import matplotlib.pyplot as plt

(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()

print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Testing images :", x_test.shape)
print("Testing labels :", y_test.shape)

plt.imshow(x_train[0],cmap="gray")
plt.title(f"Label:{y_train[0]}")
plt.show()
x_train=x_train/255.0
x_test=x_test/255.0

print(f"Minimum pixel value:{x_train.min()}")
print(f"Maximum pixel value:{x_train.max()}")

model=tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28,28)),
    tf.keras.layers.Dense(units=128,activation="relu"),
    tf.keras.layers.Dense(units=10,activation="softmax")])

model.compile(optimizer="ADAM",loss=SparseCategoricalCrossentropy(from_logits=True),metrics=["accuracy"])

history=model.fit(x_train,y_train,epochs=5,validation_split=0.2)
print(f"Training Accuracy = {history.history['accuracy'][-1]:.4f}")
print(f"Validation Accuracy= {history.history['val_accuracy'][-1]:.4f}")
loss,accuracy=model.evaluate(x_test,y_test)
print(f"Testing Accuracy={accuracy}")

prediction=model.predict(x_test[:1])
print(np.round((prediction),2))

print(np.argmax(prediction))
