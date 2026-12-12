# Predicting house prices with a simple neural network (Keras)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

# 1. Read the CSV file into a table (DataFrame)
df = pd.read_csv("house_prices.csv")
print(df.head())

# 2. Separate the inputs (features) and the output (price)
X = df.drop(columns=["price_lakh"])
y = df["price_lakh"]

# 3. Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Scale features to mean 0, standard deviation 1
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Build the network: 10 inputs -> 16 -> 8 -> 1 output (the price)
model = tf.keras.Sequential([
    tf.keras.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1)
])

# 6. Choose optimiser (with learning rate) and loss
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
              loss="mean_squared_error",
              metrics=["mean_absolute_error"])

# 7. Train
model.fit(X_train, y_train, epochs=200, verbose=0)

# 8. Test
loss, mae = model.evaluate(X_test, y_test, verbose=0)
print("Test MSE:", loss)
print("Test MAE (lakh):", mae)

# 9. Compare some predictions with the actual prices
predictions = model.predict(X_test, verbose=0).flatten()
results = pd.DataFrame({"Actual": y_test.values, "Predicted": predictions.astype(float)}).round(2)
print(results.head(10))
