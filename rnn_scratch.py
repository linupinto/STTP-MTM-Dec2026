# Tomorrow's temperature with a vanilla RNN written from scratch (NumPy only)
# Follows the slides "RNN Session 1: forward pass" and "Session 2: BPTT"
#   every day t = 1..T:  A_t = X_t Wxh + H_(t-1) Whh + bh,   H_t = tanh(A_t)
#   after day T:         Y_hat = H_T Why + by
#   loss:                L = (1/2m) ||Y_hat - Y||^2,  full-batch gradient descent
# Inputs per day: temperature and humidity. Output: next day's temperature.

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 1. Data: read the CSV and scale as on the slides
# ------------------------------------------------------------
df = pd.read_csv("kochi_weather.csv")          # columns: date, temperature, humidity

temp = (df["temperature"].values - 25) / 10    # T -> (T - 25) / 10
hum = df["humidity"].values / 100              # H -> H / 100
data = np.column_stack([temp, hum])            # one row per day   [days x 2]

# ------------------------------------------------------------
# 2. Sliding windows: T days in -> the next day's temperature out
# ------------------------------------------------------------
T = 3                                          # length of each window (days)

def make_windows(data, target, T):
    X, Y = [], []
    for i in range(len(data) - T):
        X.append(data[i:i + T])                # days i, ..., i+T-1   [T x 2]
        Y.append(target[i + T])                # temperature on day i+T
    return np.array(X), np.array(Y).reshape(-1, 1)

X, Y = make_windows(data, temp, T)             # X: m x T x 2,  Y: m x 1

split = (df["date"] < "2024-01-01").sum() - T  # train: targets in 2022-23
X_train, Y_train = X[:split], Y[:split]        # test: targets in 2024
X_test, Y_test = X[split:], Y[split:]

# ------------------------------------------------------------
# 3. Parameters: the starting weights of the slides (n = 2, n_h = 2)
# ------------------------------------------------------------
n, n_h = 2, 2                                  # input features, memory units

Wxh = np.array([[0.6, -0.4],
                [0.2,  0.5]])                  # input  -> memory   [n x n_h]
Whh = np.array([[0.5,  0.1],
                [-0.2, 0.3]])                  # memory -> memory   [n_h x n_h]
bh = np.array([0.0, 0.1])                      #                    [n_h]
Why = np.array([[0.8],
                [0.3]])                        # memory -> output   [n_h x 1]
by = np.array([0.1])                           #                    [1]

# ------------------------------------------------------------
# 4. Forward pass (Session 1)
# ------------------------------------------------------------
def forward(X):
    m = X.shape[0]
    H = [np.zeros((m, n_h))]                   # H_0 = 0, blank memory
    for t in range(1, T + 1):
        Xt = X[:, t - 1, :]                    # day t of every window   [m x n]
        A = Xt @ Wxh + H[t - 1] @ Whh + bh     # A_t = X_t Wxh + H_(t-1) Whh + bh
        H.append(np.tanh(A))                   # H_t = tanh(A_t)
    Y_hat = H[T] @ Why + by                    # Y_hat = H_T Why + by   [m x 1]
    return H, Y_hat

# ------------------------------------------------------------
# 5. Backward pass: backpropagation through time (Session 2)
# ------------------------------------------------------------
def backward(X, Y, H, Y_hat):
    m = X.shape[0]
    dY = (Y_hat - Y) / m                       # dY_hat = (1/m)(Y_hat - Y)
    dWhy = H[T].T @ dY                         # dWhy = H_T^T dY_hat
    dby = dY.sum(axis=0)                       # dby  = 1_m^T dY_hat
    dWxh = np.zeros_like(Wxh)                  # sums over the days start at 0
    dWhh = np.zeros_like(Whh)
    dbh = np.zeros_like(bh)
    dH = dY @ Why.T                            # dH_T = dY_hat Why^T
    for t in range(T, 0, -1):                  # t = T, T-1, ..., 1
        dA = dH * (1 - H[t] ** 2)              # dA_t = dH_t (.) (1 - H_t^2)
        dWxh += X[:, t - 1, :].T @ dA          # dWxh += X_t^T dA_t
        dWhh += H[t - 1].T @ dA                # dWhh += H_(t-1)^T dA_t
        dbh += dA.sum(axis=0)                  # dbh  += 1_m^T dA_t
        dH = dA @ Whh.T                        # dH_(t-1) = dA_t Whh^T
    return dWxh, dWhh, dbh, dWhy, dby

# ------------------------------------------------------------
# 6. Check: the worked example of the slides (Kochi, 3 days)
# ------------------------------------------------------------
x_ex = np.array([[[0.3, 0.7], [0.5, 0.8], [0.6, 0.8]]])   # 28/70, 30/80, 31/80
y_ex = np.array([[0.8]])                                   # Day 4: 33 C
H, y_hat = forward(x_ex)
print("h1, h2, h3:", [h.round(3).tolist() for h in H[1:]])
print("y_hat:", y_hat.round(4), "->", (25 + 10 * y_hat).round(2), "C")
print("L:", (0.5 * (y_hat - y_ex) ** 2).round(4))
for name, grad in zip(["dWxh", "dWhh", "dbh", "dWhy", "dby"], backward(x_ex, y_ex, H, y_hat)):
    print(name, grad.round(4).tolist())

# ------------------------------------------------------------
# 7. Training: full-batch gradient descent on all training windows
# ------------------------------------------------------------
eta = 0.5                                      # learning rate
epochs = 3000

for epoch in range(epochs):
    H, Y_hat = forward(X_train)
    L = np.sum((Y_hat - Y_train) ** 2) / (2 * len(X_train))   # L = (1/2m)||Y_hat - Y||^2

    dWxh, dWhh, dbh, dWhy, dby = backward(X_train, Y_train, H, Y_hat)
    Wxh -= eta * dWxh                          # W <- W - eta dW, for all five
    Whh -= eta * dWhh
    bh -= eta * dbh
    Why -= eta * dWhy
    by -= eta * dby

    if epoch % 500 == 0:
        print(f"Epoch {epoch:5d}   loss {L:.5f}")

# ------------------------------------------------------------
# 8. Testing on 2024, in degrees Celsius
# ------------------------------------------------------------
_, Y_hat = forward(X_test)
pred_C = 25 + 10 * Y_hat.ravel()               # back to C: T = 25 + 10 y
true_C = 25 + 10 * Y_test.ravel()
today_C = 25 + 10 * X_test[:, -1, 0]           # baseline: tomorrow = today
print("Test MAE (C):     ", np.mean(np.abs(pred_C - true_C)).round(3))
print("Baseline MAE (C): ", np.mean(np.abs(today_C - true_C)).round(3))
print(pd.DataFrame({"Actual": true_C, "Predicted": pred_C}).round(2).head())

# ------------------------------------------------------------
# 9. Predict tomorrow: the last T days of the file
# ------------------------------------------------------------
_, y_next = forward(data[-T:].reshape(1, T, n))
print("Forecast for the day after", df["date"].iloc[-1], ":", (25 + 10 * y_next).round(1).item(), "C")
