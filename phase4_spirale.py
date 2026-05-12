import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def generate_spiral(n_points=400, noise=0.1, seed=42):
    np.random.seed(seed)
    n = n_points // 2
    # Une spirale plus simple à apprendre au début
    theta = np.linspace(0, 3 * np.pi, n) 
    
    X0 = np.c_[theta * np.cos(theta) + np.random.randn(n)*noise, 
               theta * np.sin(theta) + np.random.randn(n)*noise]
    X1 = np.c_[theta * np.cos(theta + np.pi) + np.random.randn(n)*noise, 
               theta * np.sin(theta + np.pi) + np.random.randn(n)*noise]
    
    X = np.vstack([X0, X1]) / 10.0 # Mise à l'échelle
    y = np.hstack([np.zeros(n), np.ones(n)])
    return X, y

# --- Fonctions d'activation robustes ---
def sigmoid(x): 
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, x * alpha)

def leaky_relu_grad(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)

def bce_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# --- Initialisation ---
X, y = generate_spiral()
n_samples = X.shape[0]

np.random.seed(42)
# He Initialisation
W1 = np.random.randn(2, 64) * np.sqrt(2 / 2)
b1 = np.zeros(64)
W2 = np.random.randn(64, 64) * np.sqrt(2 / 64)
b2 = np.zeros(64)
W3 = np.random.randn(64, 1) * np.sqrt(2 / 64)
b3 = np.zeros(1)

# Momentum
vW1, vb1 = np.zeros_like(W1), np.zeros_like(b1)
vW2, vb2 = np.zeros_like(W2), np.zeros_like(b2)
vW3, vb3 = np.zeros_like(W3), np.zeros_like(b3)

lr = 0.02      # Learning rate modéré
beta = 0.9     # Momentum
n_epochs = 10000 
losses = []

print("Entraînement avec Leaky ReLU + Momentum...")

for epoch in range(n_epochs):
    # --- Forward ---
    z1 = np.dot(X, W1) + b1
    a1 = leaky_relu(z1)
    z2 = np.dot(a1, W2) + b2
    a2 = leaky_relu(z2)
    z3 = np.dot(a2, W3) + b3
    y_pred = sigmoid(z3).flatten()
    
    loss = bce_loss(y, y_pred)
    losses.append(loss)
    
    # --- Backward ---
    err3 = (y_pred - y).reshape(-1, 1)
    dW3 = np.dot(a2.T, err3) / n_samples
    db3 = np.mean(err3, axis=0)
    
    err2 = np.dot(err3, W3.T) * leaky_relu_grad(z2)
    dW2 = np.dot(a1.T, err2) / n_samples
    db2 = np.mean(err2, axis=0)
    
    err1 = np.dot(err2, W2.T) * leaky_relu_grad(z1)
    dW1 = np.dot(X.T, err1) / n_samples
    db1 = np.mean(err1, axis=0)
    
    # --- Update Momentum ---
    vW1 = beta * vW1 + (1 - beta) * dW1
    vb1 = beta * vb1 + (1 - beta) * db1
    W1 -= lr * vW1
    b1 -= lr * vb1
    
    vW2 = beta * vW2 + (1 - beta) * dW2
    vb2 = beta * vb2 + (1 - beta) * db2
    W2 -= lr * vW2
    b2 -= lr * vb2
    
    vW3 = beta * vW3 + (1 - beta) * dW3
    vb3 = beta * vb3 + (1 - beta) * db3
    W3 -= lr * vW3
    b3 -= lr * vb3
    
    if epoch % 1000 == 0:
        acc = np.mean((y_pred > 0.5) == y)
        print(f"Epoch {epoch:5d} | Loss: {loss:.4f} | Accuracy: {acc:.2%}")

# --- Final ---
final_acc = np.mean((y_pred > 0.5) == y)
print(f"\nFinal -> Loss: {loss:.4f} | Accuracy: {final_acc:.2%}")

# Visualisation
h = 0.02
x_min, x_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
y_min, y_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
grid = np.c_[xx.ravel(), yy.ravel()]
a1g = leaky_relu(np.dot(grid, W1) + b1)
a2g = leaky_relu(np.dot(a1g, W2) + b2)
zg = sigmoid(np.dot(a2g, W3) + b3).reshape(xx.shape)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.contourf(xx, yy, zg, alpha=0.4, cmap='RdBu')
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='RdBu', s=10)
plt.title(f"Spirale Finale - Acc: {final_acc:.1%}")
plt.subplot(1, 2, 2)
plt.plot(losses)
plt.title("Courbe de Loss")
plt.savefig("phase4_spirale.png")