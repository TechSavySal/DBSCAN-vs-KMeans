import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load the trained model
model = tf.keras.models.load_model("MNIST-Handwritten-Digit-Recognition/models/mnist_model.keras")

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize images
x_test = x_test / 255.0

# Select one image
image = x_test[0]

# Display image
plt.imshow(image, cmap="gray")
plt.title("Actual Label: {}".format(y_test[0]))
plt.show()

# Predict
prediction = model.predict(np.expand_dims(image, axis=0))

print("Predicted Digit:", np.argmax(prediction))