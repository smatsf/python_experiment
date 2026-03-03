import numpy as np

# XOR dataset
X = np.array([[0], [1], [0], [1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)

# Random initialization
W1 = np.random.randn(1, 2)  # input -> hidden
b1 = np.zeros((1, 2))

W2 = np.random.randn(2, 1)  # hidden -> output
b2 = np.zeros((1, 1))

lr = 0.1

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    return x * (1 - x)

# Training
for _ in range(5000):
    
    # ---- Forward pass ----
    z1 = X.dot(W1) + b1
    a1 = sigmoid(z1)
    
    z2 = a1.dot(W2) + b2
    y_pred = sigmoid(z2)
    
    # ---- Backprop ----
    error = y_pred - Y
    
    dW2 = a1.T.dot(error * sigmoid_deriv(y_pred))
    db2 = np.sum(error * sigmoid_deriv(y_pred), axis=0, keepdims=True)
    
    hidden_error = (error * sigmoid_deriv(y_pred)).dot(W2.T)
    dW1 = X.T.dot(hidden_error * sigmoid_deriv(a1))
    db1 = np.sum(hidden_error * sigmoid_deriv(a1), axis=0, keepdims=True)
    
    # ---- Update ----
    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1

# Test
print("Predictions:")
print(np.round(sigmoid(sigmoid(X.dot(W1)+b1).dot(W2)+b2), 3))
