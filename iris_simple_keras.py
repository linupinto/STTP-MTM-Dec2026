# Iris classification with a simple MLP (Keras)

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

# 1. Load data: 150 flowers, 4 features, 3 classes (0, 1, 2)
X, y = load_iris(return_X_y=True)

# 2. Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Scale features to mean 0, standard deviation 1
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Build the network: 4 inputs -> 10 hidden neurons -> 3 outputs
model = tf.keras.Sequential([
    tf.keras.Input(shape=(4,)),
    tf.keras.layers.Dense(10, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax")
])

# 5. Choose optimiser and loss
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# 6. Train
model.fit(X_train, y_train, epochs=100, verbose=0)

# 7. Test
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("Test accuracy:", acc)
