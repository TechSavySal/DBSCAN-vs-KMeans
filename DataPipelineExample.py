import numpy as np
import tensorflow as tf

x=[1,2,3,4,5]
y=[10,20,30,40,50]

dataset= (tf.data.Dataset
          .from_tensor_slices((x,y))
          .shuffle(5)
          .batch(2))

for feature,label in dataset:
    print(feature.numpy(),label.numpy())