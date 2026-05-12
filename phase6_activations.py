
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

# --- Préparation des données ---
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
X_train = X_train.reshape(-1, 784).astype('float32') / 255.0
X_test  = X_test.reshape(-1, 784).astype('float32') / 255.0

# On ajoute 'None' pour tester l'activation linéaire (cas limite)
activations = ['sigmoid', 'tanh', 'relu', None]
results = []
histories = {}

print("Début des tests comparatifs...")

for act in activations:
    act_name = act if act is not None else "linear"
    print(f"Entraînement avec l'activation : {act_name}...")
    
    # 1. Reproductibilité
    tf.random.set_seed(42)
    np.random.seed(42)
    
    # 2. Construction du modèle
    model = keras.Sequential([
        keras.layers.Dense(128, activation=act, input_shape=(784,)),
        keras.layers.Dense(64, activation=act),
        keras.layers.Dense(10, activation='softmax') # Toujours softmax en sortie
    ])
    
    # 3. Compilation
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # 4. Entraînement
    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        verbose=0 # On cache les logs pour plus de lisibilité
    )
    train_time = time.time() - start_time
    
    # 5. Évaluation
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    
    # 6. Recherche du point de convergence (val_loss < 0.1)
    val_losses = history.history['val_loss']
    conv_epoch = "N/A"
    for i, loss in enumerate(val_losses):
        if loss < 0.1:
            conv_epoch = i + 1
            break
            
    # 7. Stockage
    results.append({
        'activation': act_name,
        'val_loss_final': val_losses[-1],
        'test_accuracy': test_acc,
        'convergence_epoch_sub01': conv_epoch,
        'train_time_s': train_time
    })
    histories[act_name] = val_losses

# --- Tableau Récapitulatif ---
print("\n=== TABLEAU COMPARATIF ===")
print(f"{'Activation':10s} | {'Val loss (E10)':15s} | {'Test Accuracy':14s} | {'Epoch < 0.1 loss':16s} | {'Temps (s)':10s}")
print("-" * 85)
for r in results:
    conv = str(r['convergence_epoch_sub01'])
    print(f"{r['activation']:10s} | {r['val_loss_final']:.4f}          | {r['test_accuracy']:.4f}         | {conv:16s} | {r['train_time_s']:.0f}")

# --- Courbes de Loss ---
plt.figure(figsize=(10, 6))
for activation, val_losses in histories.items():
    plt.plot(range(1, 11), val_losses, label=activation, linewidth=2)

plt.axhline(y=0.1, color='r', linestyle='--', alpha=0.3, label='Seuil 0.1')
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("Impact de l'activation sur la convergence (MNIST)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("phase6_activations_curve.png", dpi=100, bbox_inches='tight')

print("\nCourbe sauvegardée : phase6_activations_curve.png")