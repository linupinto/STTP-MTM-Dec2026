# Iris classification with an MLP written from scratch (NumPy only)
# Follows the slide "All formulas at once: output with activation g"
#   - Any number of layers: edit layer_sizes
#   - Hidden activation sigma (sigmoid, tanh or relu)
#   - One output neuron with sigmoid activation g
#   - Loss L = (1/2m) ||Y_hat - Y||^2, full-batch gradient descent
#
# A sigmoid output lies between 0 and 1, so the three classes are coded as
# targets 0, 0.5 and 1 (label / 2):
#   setosa -> 0,  versicolor -> 0.5,  virginica -> 1
# The predicted class is the nearest of these three values.

import numpy as np
from sklearn.datasets import load_iris   # used only to get the data

np.random.seed(0)

# ------------------------------------------------------------
# 1. Data
# ------------------------------------------------------------
X, y = load_iris(return_X_y=True)        # X: 150 x 4, y: 0 / 1 / 2

idx = np.random.permutation(len(X))      # shuffle, then 120 train / 30 test
X_train, y_train = X[idx[:120]], y[idx[:120]]
X_test, y_test = X[idx[120:]], y[idx[120:]]

mean, std = X_train.mean(axis=0), X_train.std(axis=0)
X_train = (X_train - mean) / std         # scale with training statistics
X_test = (X_test - mean) / std

Y = (y_train / 2).reshape(-1, 1)         # targets 0, 0.5, 1   [m x 1]

# ------------------------------------------------------------
# 2. Network structure and activations
# ------------------------------------------------------------
layer_sizes = [4, 10, 1]                 # [n_0 = inputs, n_1, ..., n_K = 1 output]
K = len(layer_sizes) - 1                 # number of layers with weights
hidden = "sigmoid"                       # hidden activation: "sigmoid", "tanh" or "relu"

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# hidden activation sigma and its derivative sigma'
if hidden == "sigmoid":
    sigma = sigmoid
    dsigma = lambda z: sigmoid(z) * (1 - sigmoid(z))
elif hidden == "tanh":
    sigma = np.tanh
    dsigma = lambda z: 1 - np.tanh(z) ** 2
else:  # relu
    sigma = lambda z: np.maximum(0, z)
    dsigma = lambda z: (z > 0).astype(float)

# output activation g = sigmoid and its derivative g'
g = sigmoid
dg = lambda z: sigmoid(z) * (1 - sigmoid(z))

# ------------------------------------------------------------
# 3. Initialise W^(l) [n_(l-1) x n_l] and b^(l) [n_l]
# ------------------------------------------------------------
W = [None] * (K + 1)                     # index 1..K, as on the slide
b = [None] * (K + 1)
for l in range(1, K + 1):
    W[l] = np.random.randn(layer_sizes[l - 1], layer_sizes[l]) * np.sqrt(1 / layer_sizes[l - 1])
    b[l] = np.zeros(layer_sizes[l])

# ------------------------------------------------------------
# 4. Forward pass
# ------------------------------------------------------------
def forward(X):
    A = [X] + [None] * K                 # A^(0) = X
    Z = [None] * (K + 1)
    for l in range(1, K):                # hidden layers l = 1, ..., K-1
        Z[l] = A[l - 1] @ W[l] + b[l]
        A[l] = sigma(Z[l])
    Z[K] = A[K - 1] @ W[K] + b[K]        # output layer
    A[K] = g(Z[K])                       # Y_hat = A^(K) = g(Z^(K))   [m x 1]
    return Z, A

# ------------------------------------------------------------
# 5. Training: backward pass and gradient descent
# ------------------------------------------------------------
eta = 0.5                                # learning rate
epochs = 5000
m = X_train.shape[0]

for epoch in range(epochs):

    Z, A = forward(X_train)
    Y_hat = A[K]

    L = np.sum((Y_hat - Y) ** 2) / (2 * m)          # L = (1/2m) ||Y_hat - Y||^2

    # Output layer
    dA = (Y_hat - Y) / m                            # dA^(K) = (1/m)(Y_hat - Y)
    dZ = dA * dg(Z[K])                              # dZ^(K) = dA^(K) (.) g'(Z^(K))

    # For l = K, K-1, ..., 1
    for l in range(K, 0, -1):
        dW = A[l - 1].T @ dZ                        # dW^(l) = (A^(l-1))^T dZ^(l)
        db = dZ.sum(axis=0)                         # db^(l) = 1_m^T dZ^(l)
        if l > 1:
            dA = dZ @ W[l].T                        # dA^(l-1) = dZ^(l) (W^(l))^T
            dZ = dA * dsigma(Z[l - 1])              # dZ^(l-1) = dA^(l-1) (.) sigma'(Z^(l-1))
        W[l] -= eta * dW                            # W^(l) <- W^(l) - eta dW^(l)
        b[l] -= eta * db                            # b^(l) <- b^(l) - eta db^(l)

    if epoch % 500 == 0:
        print(f"Epoch {epoch:5d}   loss {L:.5f}")

# ------------------------------------------------------------
# 6. Testing: nearest of 0, 0.5, 1  ->  class 0, 1, 2
# ------------------------------------------------------------
_, A = forward(X_test)
predicted = np.round(2 * A[K].ravel()).astype(int)
accuracy = np.mean(predicted == y_test)
print("Predicted:", predicted)
print("True:     ", y_test)
print("Test accuracy:", accuracy)
