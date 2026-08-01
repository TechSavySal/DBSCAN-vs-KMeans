import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping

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
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(units=10,activation="softmax")
])

model.compile(optimizer="adam",loss=SparseCategoricalCrossentropy(),metrics=["accuracy"])

early_stop=EarlyStopping(monitor="val_loss",patience=3,restore_best_weights=True)

training_dataset=(
    tf.data.Dataset
    .from_tensor_slices((x_train[:48000],y_train[:48000]))
    .shuffle(1000)
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
)
val_dataset=(
    tf.data.Dataset
    .from_tensor_slices((x_train[48000:],y_train[48000:]))
    .batch(32)
)
history=model.fit(training_dataset,epochs=5,validation_data=val_dataset)
#history=model.fit(x_train,y_train,epochs=30,validation_split=0.2,callbacks=[early_stop])
print(f"Training accuracy={history.history['accuracy'][-1]:.4f}")
print(f"Validation accuracy={history.history['val_accuracy'][-1]:.4f}")

test_loss,test_accuracy=model.evaluate(x_test,y_test)
print(f"Testing accuracy={test_accuracy:.4f}")
prediction=model.predict(x_test)
predicted_labels=np.argmax(prediction,axis=1)
print(predicted_labels[:10])
#print(np.argmax(prediction[:10]))

model.save("MNIST-Handwritten-Digit-Recognition/models/mnist_model.keras")
print("Model saved successfully!")