import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()

plt.imshow(x_train[0],cmap="gray")
plt.title(f"Label:{y_train[0]}")
plt.show()