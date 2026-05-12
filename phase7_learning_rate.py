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

learning_rates = [1e-7, 1e-3, 1.0]
lr_labels = ['trop petit (1e-7)', 'sweet spot (1e-3)', 'trop grand (1.0)']
results = []
histories = {}

print("Début des tests de Learning Rate...")

for lr, label in zip(learning_rates, lr_labels):
    print(f"Test du LR : {label}...")
    
    tf.random.set_seed(42)
    np.random.seed(42)
    
    # Architecture 2-64-64-1 (ici 784-128-64-10 pour MNIST)
    model = keras.Sequential([
        keras.layers.Dense(128, activation='relu', input_shape=(784,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(10, activation='softmax')
    ])
    
    # Compilation avec le LR spécifique
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        verbose=0
    )
    train_time = time.time() - start_time
    
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    
    results.append({
        'lr': lr,
        'label': label,
        'val_loss_final': history.history['val_loss'][-1],
        'test_accuracy': test_acc,
        'train_time_s': train_time,
        'delta_loss': history.history['val_loss'][0] - history.history['val_loss'][-1]
    })
    histories[label] = history.history['val_loss']

# --- Tableau Récapitulatif ---
print("\n=== TABLEAU COMPARATIF LEARNING RATE ===")
print(f"{'LR':8s} | {'Label':24s} | {'Val loss final':14s} | {'Test acc':10s} | {'Temps (s)':10s}")
print("-" * 85)
for r in results:
    print(f"{r['lr']:.0e}    | {r['label']:24s} | {r['val_loss_final']:.4f}         | {r['test_accuracy']:.4f}     | {r['train_time_s']:.0f}")

# --- Analyse du cas LR très petit ---
r_small = results[0]
print(f"\nZoom sur LR=1e-7 : Delta loss en 10 epochs = {r_small['delta_loss']:.6f}")
if r_small['delta_loss'] < 0.01:
    print("Verdict : Le réseau est 'congelé'. Il faudrait des millions d'epochs pour converger.")

# --- Courbes de Loss (Échelle Log) ---
plt.figure(figsize=(10, 6))
for label, val_losses in histories.items():
    plt.plot(range(1, 11), val_losses, label=label, linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Val Loss (Log Scale)")
plt.yscale('log') # Indispensable pour voir les différences d'ordres de grandeur
plt.title("Impact du learning rate sur la convergence (MNIST)")
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.savefig("phase7_lr_curve.png", dpi=100, bbox_inches='tight')

print("\nCourbe sauvegardée : phase7_lr_curve.png")