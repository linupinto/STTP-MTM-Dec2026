# House-price regression with a multilayer perceptron written from scratch (NumPy)
# Any number of hidden layers: set them in layer_sizes (Section 4)
# Hidden layers: sigmoid. Output layer: linear. Loss: L = 1/(2m) ||Y_hat - Y||^2
# Needs the file house_prices.csv in the same folder

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

np.random.seed(42)            # same initial weights every run

# ------------------------------------------------------------
# 1. LOAD THE DATA WITH PANDAS
# ------------------------------------------------------------
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)

df = pd.read_csv("house_prices.csv")
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print(df.head())

# ------------------------------------------------------------
# 2. FEATURES, TARGET AND TRAIN-TEST SPLIT
# ------------------------------------------------------------
target = "price_lakh"
features = [c for c in df.columns if c != target]

train_df = df.sample(frac=0.8, random_state=42)      # 400 rows
test_df = df.drop(train_df.index)                     # 100 rows

# ------------------------------------------------------------
# 3. STANDARDISE (training statistics) AND CONVERT TO NUMPY
# ------------------------------------------------------------
mean = train_df.mean()
std = train_df.std()

train_s = (train_df - mean) / std
test_s = (test_df - mean) / std

X_train = train_s[features].to_numpy()     # (400,10)
Y_train = train_s[[target]].to_numpy()     # (400,1)
X_test = test_s[features].to_numpy()       # (100,10)
Y_test = test_s[[target]].to_numpy()       # (100,1)

# ------------------------------------------------------------
# 4. NETWORK: ANY NUMBER OF LAYERS
# ------------------------------------------------------------
layer_sizes = [10, 16, 8, 1]      # (n0, n1, ..., nK): try [10, 32, 16, 8, 1] or [10, 8, 1]
K = len(layer_sizes) - 1          # number of layers with weights

eta = 0.2                         # learning rate
epochs = 8000

# W[l], b[l] for l = 1, ..., K  (index 0 is unused, so the indices match the slides)
W = [None]
b = [None]
for l in range(1, K + 1):
    n_in, n_out = layer_sizes[l - 1], layer_sizes[l]
    W.append(np.random.randn(n_in, n_out) * np.sqrt(1 / n_in))   # w ~ N(0, 1/n_in)
    b.append(np.zeros((1, n_out)))

for l in range(1, K + 1):
    print(f"Layer {l}:  W{l} {W[l].shape}   b{l} {b[l].shape}")
print("Number of parameters:", sum(W[l].size + b[l].size for l in range(1, K + 1)))

def forward(X):
    """Return the lists Z and A; A[0] = X and A[K] = Y_hat."""
    Z = [None]
    A = [X]
    for l in range(1, K + 1):
        Z.append(A[l - 1] @ W[l] + b[l])          # Z(l) = A(l-1) W(l) + b(l)
        if l < K:
            A.append(sigmoid(Z[l]))               # hidden layer: sigmoid
        else:
            A.append(Z[l])                        # output layer: linear
    return Z, A

# ------------------------------------------------------------
# 5. TRAINING LOOP (full batch, m = 400)
# ------------------------------------------------------------
m = X_train.shape[0]
train_loss = []
test_loss = []

for epoch in range(epochs + 1):
    # forward pass
    Z, A = forward(X_train)
    Y_hat = A[K]
    L = np.sum((Y_hat - Y_train) ** 2) / (2 * m)
    train_loss.append(L)

    # test loss (measured only)
    Y_hat_test = forward(X_test)[1][K]
    test_loss.append(np.sum((Y_hat_test - Y_test) ** 2) / (2 * len(Y_test)))

    # backward pass
    dW = [None] * (K + 1)
    db = [None] * (K + 1)
    dZ = (Y_hat - Y_train) / m                    # output delta (linear output)
    for l in range(K, 0, -1):                     # l = K, K-1, ..., 1
        dW[l] = A[l - 1].T @ dZ                   # dW(l) = A(l-1)^T dZ(l)
        db[l] = dZ.sum(axis=0, keepdims=True)     # db(l) = 1^T dZ(l)
        if l > 1:
            dA = dZ @ W[l].T                      # dA(l-1) = dZ(l) W(l)^T   (old W)
            dZ = dA * A[l - 1] * (1 - A[l - 1])   # dZ(l-1) = dA(l-1) * sigma'(Z(l-1))

    # update
    for l in range(1, K + 1):
        W[l] = W[l] - eta * dW[l]
        b[l] = b[l] - eta * db[l]

    if epoch % 1000 == 0:
        print(f"epoch {epoch:5d}   train loss = {L:.5f}   test loss = {test_loss[-1]:.5f}")

# ------------------------------------------------------------
# 6. EVALUATION (in Rs lakh)
# ------------------------------------------------------------
def predict(X):
    Y_s = forward(X)[1][K]
    return Y_s[:, 0] * std[target] + mean[target]      # undo the standardisation

def metrics(y, y_pred):
    mse = np.mean((y - y_pred) ** 2)
    mae = np.mean(np.abs(y - y_pred))
    r2 = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return [mse, np.sqrt(mse), mae, r2]

y_train = train_df[target].to_numpy()
y_test = test_df[target].to_numpy()
pred_train = predict(X_train)
pred_test = predict(X_test)

results = pd.DataFrame({"train": metrics(y_train, pred_train),
                        "test": metrics(y_test, pred_test)},
                       index=["MSE", "RMSE", "MAE", "R^2"])
print(results.round(4))

comparison = pd.DataFrame({"actual": y_test, "predicted": pred_test.round(2)})
comparison["error"] = (comparison["predicted"] - comparison["actual"]).round(2)
print(comparison.head(8))

# ------------------------------------------------------------
# 7. PLOTS
# ------------------------------------------------------------
blue = "#002147"      # Oxford Blue
grey = "#7A8290"

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["cmr10", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["axes.formatter.use_mathtext"] = True
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))

ax[0].plot(train_loss, color=blue, label="training loss")
ax[0].plot(test_loss, color=grey, linestyle="--", label="test loss")
ax[0].set_yscale("log")
ax[0].set_title("(a) Loss  $L=\\frac{1}{2m}\\|\\hat{Y}-Y\\|^2$", color=blue)
ax[0].set_xlabel("epoch")
ax[0].set_ylabel("loss (standardised, log scale)")
ax[0].legend(frameon=False)

ax[1].scatter(y_test, pred_test, s=18, color=blue, alpha=0.75)
lims = [min(y_test.min(), pred_test.min()) - 5, max(y_test.max(), pred_test.max()) + 5]
ax[1].plot(lims, lims, color=grey, linestyle="--", label="perfect prediction")
ax[1].set_xlim(lims); ax[1].set_ylim(lims)
ax[1].set_title(f"(b) Test set: predicted vs actual, layers {layer_sizes}", color=blue, fontsize=11)
ax[1].set_xlabel("actual price (Rs lakh)")
ax[1].set_ylabel("predicted price (Rs lakh)")
ax[1].legend(frameon=False, loc="upper left")

plt.tight_layout()
plt.savefig("house_plots_general.png", dpi=200)
plt.show()
