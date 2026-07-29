# MNIST Handwritten Digit Recognition using TensorFlow

# Project Overview

This project uses a Neural Network built with TensorFlow and Keras to recognize handwritten digits (0–9) from the MNIST dataset.

# Features

 Load MNIST dataset
 Normalize image pixels
 Build a Neural Network
 Train the model
 Evaluate accuracy
 Predict handwritten digits
 Save and reload trained model

# Technologies

 Python
 TensorFlow
 NumPy
 Matplotlib

# Model Architecture

Input (28×28)
↓
Flatten
↓
Dense (128, ReLU)
↓
Dense (10, Softmax)

# Dataset

- MNIST
- 60,000 Training Images
- 10,000 Test Images

# Results

Training Accuracy : 98.5%

Validation Accuracy : 97.47%

Testing Accuracy : 97.60%

# How to Run

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py
```

# Author

Salman Ahmad