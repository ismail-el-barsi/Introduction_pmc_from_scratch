import numpy as np

# Données d'entrée (4 exemples, 2 caractéristiques chacune)
X = np.array([
    [0.2, 0.1],
    [0.8, 0.9],
    [0.3, 0.7],
    [0.9, 0.2],
])

# Étiquettes réelles (Ground Truth)
y = np.array([0, 1, 1, 0])

def sigmoid(x):
    """Fonction d'activation pour transformer la sortie en probabilité (0 à 1)."""
    return 1 / (1 + np.exp(-x))

def forward(X, w, b):
    """
    Calcule la sortie du neurone.
    z = somme pondérée
    a = activation (sigmoid)
    """
    z = np.dot(X, w) + b
    return sigmoid(z)

def compute_loss(y_true, y_pred):
    """
    Calcule l'erreur via la Binary Cross-Entropy.
    On 'clame' les prédictions pour éviter log(0) qui renvoie NaN.
    """
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    # Formule : -mean( y*log(ŷ) + (1-y)*log(1-ŷ) )
    loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return loss

# --- Phase de test ---

# 1. Scénario initial (Poids fixés)
w = np.array([0.5, -0.3])
b = 0.1

y_pred = forward(X, w, b)
loss = compute_loss(y, y_pred)

print("--- Scénario Normal ---")
print(f"Prédictions : {y_pred.round(3)}")
print(f"Étiquettes  : {y}")
print(f"Loss BCE    : {loss:.4f}")

# 2. Cas limite : Entrées nulles
# Si X = 0, z = b, donc y_pred = sigmoid(b)
y_pred_zero = forward(np.zeros((4, 2)), w, b)
print(f"\n--- Cas Limite (X=0) ---")
print(f"Prédictions (doivent être sigmoid(0.1)) : {y_pred_zero.round(3)}")

# 3. Scénario adversarial : Poids à zéro
# Si w=0 et b=0, z=0, donc sigmoid(0) = 0.5
w_adv = np.zeros(2)
b_adv = 0
y_pred_adv = forward(X, w_adv, b_adv)
loss_adv = compute_loss(y, y_pred_adv)
print(f"\n--- Scénario Adversarial (w=0, b=0) ---")
print(f"Loss (doit être ~0.693) : {loss_adv:.4f}")