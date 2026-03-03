import numpy as np

# Training data (y = 2x)
X = np.array([[1], [2], [3], [4]], dtype=float)
y = np.array([[2], [4], [6], [8]], dtype=float)

# Initialize weight and bias randomly
W = np.random.randn(1, 1)
b = np.random.randn(1)

# Learning rate
lr = 0.01

# Training loop
for epoch in range(1000):
    # Forward pass
    y_pred = X.dot(W) + b
    
    # Compute loss (Mean Squared Error)
    loss = np.mean((y - y_pred) ** 2)
    
    # Backpropagation (derivatives)
    dW = -2 * np.mean(X * (y - y_pred))
    db = -2 * np.mean(y - y_pred)
    
    # Update parameters
    W -= lr * dW
    b -= lr * db

# Test
print("Trained Weight:", W)
print("Trained Bias:", b)
print("Prediction for x=5:", 5 * W + b)
