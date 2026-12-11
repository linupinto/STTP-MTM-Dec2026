# Tomorrow's temperature with a vanilla RNN in TensorFlow / Keras
# The same model as the slides and as rnn_scratch.py:
#   A_t = X_t Wxh + H_(t-1) Whh + bh,  H_t = tanh(A_t),  Y_hat = H_T Why + by

import numpy as np
import pandas as pd
import tensorflow as tf

tf.keras.utils.set_random_seed(0)              # same results on every run

# 1. Read the CSV and scale as on the slides
df = pd.read_csv("kochi_weather.csv")
temp = (df["temperature"].values - 25) / 10    # T -> (T - 25) / 10
hum = df["humidity"].values / 100              # H -> H / 100
data = np.column_stack([temp, hum])            # [days x 2]

# 2. Sliding windows: T days in -> the next day's temperature out
T = 3

def make_windows(data, target, T):
    X, Y = [], []
    for i in range(len(data) - T):
        X.append(data[i:i + T])
        Y.append(target[i + T])
    return np.array(X), np.array(Y).reshape(-1, 1)

X, Y = make_windows(data, temp, T)             # X: m x T x 2,  Y: m x 1

# 3. Split by time: train on 2022-23, test on 2024
split = (df["date"] < "2024-01-01").sum() - T
X_train, Y_train = X[:split], Y[:split]
X_test, Y_test = X[split:], Y[split:]

# 4. Build the network: SimpleRNN (the memory) + Dense (the output)
n_h = 2                                        # memory units
model = tf.keras.Sequential([
    tf.keras.Input(shape=(T, 2)),              # T days, 2 features per day
    tf.keras.layers.SimpleRNN(n_h, activation="tanh"),
    tf.keras.layers.Dense(1)                   # linear output: a temperature
])
model.summary()                                # 13 parameters, as on the slides

# 5. Start from the slides' weights and check the worked example
model.set_weights([np.array([[0.6, -0.4], [0.2, 0.5]]),     # Wxh  (kernel)
                   np.array([[0.5, 0.1], [-0.2, 0.3]]),     # Whh  (recurrent_kernel)
                   np.array([0.0, 0.1]),                    # bh
                   np.array([[0.8], [0.3]]),                # Why
                   np.array([0.1])])                        # by
x_ex = np.array([[[0.3, 0.7], [0.5, 0.8], [0.6, 0.8]]])
print("Worked example y_hat:", model.predict(x_ex, verbose=0).round(4))   # 0.7003

# 6. Choose the optimiser (learning rate) and the loss
model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.1),
              loss="mean_squared_error",
              metrics=["mean_absolute_error"])

# 7. Train
history = model.fit(X_train, Y_train, epochs=100, batch_size=32, verbose=0)
print("Final training loss:", round(history.history["loss"][-1], 5))

# 8. The learnt matrices are exactly Wxh, Whh, bh, Why, by of the slides
Wxh, Whh, bh = model.layers[0].get_weights()
Why, by = model.layers[1].get_weights()
H = np.zeros((len(X_test), n_h))               # our own forward pass, H_0 = 0
for t in range(T):
    H = np.tanh(X_test[:, t, :] @ Wxh + H @ Whh + bh)
print("Largest difference from Keras:", np.abs(H @ Why + by - model.predict(X_test, verbose=0)).max())

# 9. Test on 2024, in degrees Celsius
pred_C = 25 + 10 * model.predict(X_test, verbose=0).ravel().astype(float)
true_C = 25 + 10 * Y_test.ravel()
today_C = 25 + 10 * X_test[:, -1, 0]           # baseline: tomorrow = today
print("Test MAE (C):     ", np.mean(np.abs(pred_C - true_C)).round(3))
print("Baseline MAE (C): ", np.mean(np.abs(today_C - true_C)).round(3))
print(pd.DataFrame({"Actual": true_C, "Predicted": pred_C}).round(2).head())

# 10. Predict tomorrow from the last T days of the file
y_next = model.predict(data[-T:].reshape(1, T, 2), verbose=0)
print("Forecast for the day after", df["date"].iloc[-1], ":", (25 + 10 * y_next).round(1).item(), "C")
