import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

# ---- 1. Chargement & Préparation ----
data = load_breast_cancer()
X, y = data.data, data.target
n_features = X.shape[1]

# Split 80/20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalisation (Critique pour NumPy !)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test) # On utilise les stats du train

print(f"Dataset : Breast Cancer | Features : {n_features}")
print(f"Train size : {X_train.shape[0]} | Test size : {X_test.shape[0]}")

# ---- 2. Utilitaires ----
def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def relu(x): return np.maximum(0, x)
def relu_grad(x): return (x > 0).astype(float)
def bce_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# ---- 3. Pipeline Numpy From-Scratch ----
np.random.seed(42)
# Architecture [n_features -> 16 -> 8 -> 1]
# He Initialization : std = sqrt(2 / n_in)
W1 = np.random.randn(n_features, 16) * np.sqrt(2 / n_features)
b1 = np.zeros(16)
W2 = np.random.randn(16, 8) * np.sqrt(2 / 16)
b2 = np.zeros(8)
W3 = np.random.randn(8, 1) * np.sqrt(2 / 8)
b3 = np.zeros(1)

lr = 0.01
epochs_np = 200
losses_np = []

start_np = time.time()
for epoch in range(epochs_np):
    # Forward
    z1 = np.dot(X_train, W1) + b1
    a1 = relu(z1)
    z2 = np.dot(a1, W2) + b2
    a2 = relu(z2)
    z3 = np.dot(a2, W3) + b3
    y_pred_train = sigmoid(z3).flatten()
    
    losses_np.append(bce_loss(y_train, y_pred_train))
    
    # Backward
    err3 = (y_pred_train - y_train).reshape(-1, 1)
    dW3 = np.dot(a2.T, err3) / len(y_train)
    db3 = np.mean(err3, axis=0)
    
    err2 = np.dot(err3, W3.T) * relu_grad(z2)
    dW2 = np.dot(a1.T, err2) / len(y_train)
    db2 = np.mean(err2, axis=0)
    
    err1 = np.dot(err2, W2.T) * relu_grad(z1)
    dW1 = np.dot(X_train.T, err1) / len(y_train)
    db1 = np.mean(err1, axis=0)
    
    # Update
    W3 -= lr * dW3; b3 -= lr * db3
    W2 -= lr * dW2; b2 -= lr * db2
    W1 -= lr * dW1; b1 -= lr * db1

time_np = time.time() - start_np

# Eval Numpy
z1_t = np.dot(X_test, W1) + b1
a1_t = relu(z1_t)
z2_t = np.dot(a1_t, W2) + b2
a2_t = relu(z2_t)
y_pred_test_np = sigmoid(np.dot(a2_t, W3) + b3).flatten()
acc_np = np.mean((y_pred_test_np > 0.5) == y_test)

# ---- 4. Pipeline Keras ----
model_k = keras.Sequential([
    keras.layers.Dense(16, activation='relu', input_shape=(n_features,)),
    keras.layers.Dense(8, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

model_k.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

start_k = time.time()
history_k = model_k.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1, verbose=0)
time_k = time.time() - start_k

loss_k, acc_k = model_k.evaluate(X_test, y_test, verbose=0)

# ---- 5. Comparaison & Visualisation ----
print(f"\n{'Moteur':15s} | {'Loss':10s} | {'Accuracy':10s} | {'Temps':10s}")
print("-" * 55)
print(f"{'Numpy':15s} | {losses_np[-1]:.4f}     | {acc_np:.4f}       | {time_np:.2f}s")
print(f"{'Keras':15s} | {loss_k:.4f}     | {acc_k:.4f}       | {time_k:.2f}s")

# Graphes
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(losses_np, label='Numpy Loss')
plt.plot(history_k.history['loss'], label='Keras Loss')
plt.title("Convergence Loss")
plt.legend()

plt.subplot(1, 2, 2)
methods = ['Numpy', 'Keras']
accs = [acc_np, acc_k]
plt.bar(methods, accs, color=['orange', 'blue'])
plt.ylim(0.8, 1.0)
plt.title("Accuracy Comparée")
plt.savefig("phase8_comparaison.png")

# --- Scénario Adversarial ---
X_extreme = np.array([[99.0] * n_features]) 
X_extreme_scaled = scaler.transform(X_extreme)
pred_ext = model_k.predict(X_extreme_scaled, verbose=0)
print(f"\nPrédiction sur donnée extrême : {pred_ext[0][0]:.6f}")