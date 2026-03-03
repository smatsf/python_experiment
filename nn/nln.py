import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

X = np.array([[0], [1]])
y = np.array([[0], [1]])

W = np.random.randn(1, 1)
b = np.random.randn(1)
lr = 0.1

for _ in range(2000):
    z = X.dot(W) + b
    y_pred = sigmoid(z)
    
    loss = np.mean((y - y_pred) ** 2)
    
    dz = (y_pred - y) * y_pred * (1 - y_pred)
    dW = X.T.dot(dz) / len(X)
    db = np.mean(dz)
    
    W -= lr * dW
    b -= lr * db

print("Predictions:", sigmoid(X.dot(W) + b))
