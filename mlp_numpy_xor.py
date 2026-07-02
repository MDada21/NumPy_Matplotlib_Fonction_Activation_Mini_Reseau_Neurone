"""
Mini reseau de neurones multicouche avec NumPy et Matplotlib.

Objectifs couverts :
- fonctions d'activation : sigmoid, tanh, ReLU, Leaky ReLU ;
- visualisation comparative et grille 2x2 ;
- reseau Entree -> Couche cachee -> Sortie ;
- forward propagation, backpropagation, entrainement ;
- etude du taux d'apprentissage, du nombre de neurones caches et de l'activation ;
- evaluation : accuracy, matrice de confusion, courbe ROC.

Le code n'utilise que NumPy et Matplotlib.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FIGURES_DIR = Path("figures")


# ---------------------------------------------------------------------------
# 1. Fonctions d'activation et derivees
# ---------------------------------------------------------------------------


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative_from_activation(a):
    return a * (1.0 - a)


def tanh(z):
    return np.tanh(z)


def tanh_derivative_from_activation(a):
    return 1.0 - a**2


def relu(z):
    return np.maximum(0.0, z)


def relu_derivative_from_z(z):
    return (z > 0.0).astype(float)


def leaky_relu(z, alpha=0.01):
    return np.where(z > 0.0, z, alpha * z)


def leaky_relu_derivative_from_z(z, alpha=0.01):
    return np.where(z > 0.0, 1.0, alpha)


ACTIVATIONS = {
    "sigmoid": {
        "function": sigmoid,
        "derivative": lambda z, a: sigmoid_derivative_from_activation(a),
    },
    "tanh": {
        "function": tanh,
        "derivative": lambda z, a: tanh_derivative_from_activation(a),
    },
    "relu": {
        "function": relu,
        "derivative": lambda z, a: relu_derivative_from_z(z),
    },
    "leaky_relu": {
        "function": leaky_relu,
        "derivative": lambda z, a: leaky_relu_derivative_from_z(z),
    },
}


# ---------------------------------------------------------------------------
# 2. Visualisations des fonctions d'activation
# ---------------------------------------------------------------------------


def plot_activation_functions():
    FIGURES_DIR.mkdir(exist_ok=True)
    x = np.linspace(-5.0, 5.0, 400)
    activation_values = {
        "Sigmoid": sigmoid(x),
        "Tanh": tanh(x),
        "ReLU": relu(x),
        "Leaky ReLU": leaky_relu(x),
    }

    plt.figure(figsize=(10, 6))
    for name, values in activation_values.items():
        plt.plot(x, values, label=name, linewidth=2)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Comparaison des fonctions d'activation")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "activations_comparaison.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (name, values) in zip(axes.ravel(), activation_values.items()):
        ax.plot(x, values, linewidth=2)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Fonctions d'activation - grille 2x2")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "activations_grille_2x2.png", dpi=160)
    plt.close()


# ---------------------------------------------------------------------------
# 3. Jeu de donnees synthetique XOR
# ---------------------------------------------------------------------------


def make_noisy_xor(n_per_quadrant=100, noise=0.22, seed=42):
    """
    Cree un jeu de donnees XOR en 2D.

    Classe 0 : points pres de (-1, -1) et (1, 1)
    Classe 1 : points pres de (-1, 1) et (1, -1)
    """
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [-1.0, -1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ]
    )
    labels = np.array([0, 1, 1, 0])

    x_parts = []
    y_parts = []
    for center, label in zip(centers, labels):
        x_parts.append(center + noise * rng.normal(size=(n_per_quadrant, 2)))
        y_parts.append(np.full((n_per_quadrant, 1), label))

    x = np.vstack(x_parts)
    y = np.vstack(y_parts)
    permutation = rng.permutation(len(x))
    return x[permutation], y[permutation]


def train_test_split(x, y, test_ratio=0.25, seed=123):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x))
    split_index = int(len(x) * (1.0 - test_ratio))
    train_idx = indices[:split_index]
    test_idx = indices[split_index:]
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]


def standardize_train_test(x_train, x_test):
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-8
    return (x_train - mean) / std, (x_test - mean) / std


# ---------------------------------------------------------------------------
# 4-6. Reseau MLP, propagation avant, backpropagation, entrainement
# ---------------------------------------------------------------------------


class NeuralNetwork:
    """Reseau Entree -> Couche cachee -> Sortie pour classification binaire."""

    def __init__(
        self,
        input_size,
        hidden_size,
        activation="tanh",
        learning_rate=0.1,
        seed=0,
    ):
        if activation not in ACTIVATIONS:
            raise ValueError(f"Activation inconnue : {activation}")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.activation_name = activation
        self.activation = ACTIVATIONS[activation]["function"]
        self.activation_derivative = ACTIVATIONS[activation]["derivative"]

        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / input_size), size=(input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / hidden_size), size=(hidden_size, 1))
        self.b2 = np.zeros((1, 1))

    def forward(self, x):
        z1 = x @ self.w1 + self.b1
        a1 = self.activation(z1)
        z2 = a1 @ self.w2 + self.b2
        a2 = sigmoid(z2)
        return {
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
        }

    def compute_loss(self, y_true, y_proba):
        eps = 1e-12
        y_proba = np.clip(y_proba, eps, 1.0 - eps)
        loss = -np.mean(y_true * np.log(y_proba) + (1.0 - y_true) * np.log(1.0 - y_proba))
        return float(loss)

    def backward(self, x, y, cache):
        m = len(x)

        # Avec sigmoid + binary cross entropy : dZ2 = A2 - Y.
        dz2 = cache["a2"] - y
        dw2 = cache["a1"].T @ dz2 / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        da1 = dz2 @ self.w2.T
        dz1 = da1 * self.activation_derivative(cache["z1"], cache["a1"])
        dw1 = x.T @ dz1 / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        self.w2 -= self.learning_rate * dw2
        self.b2 -= self.learning_rate * db2
        self.w1 -= self.learning_rate * dw1
        self.b1 -= self.learning_rate * db1

    def fit(self, x, y, epochs=3000, verbose=False):
        history = []
        for epoch in range(epochs):
            cache = self.forward(x)
            loss = self.compute_loss(y, cache["a2"])
            self.backward(x, y, cache)
            history.append(loss)

            if verbose and (epoch == 0 or (epoch + 1) % 500 == 0):
                print(f"epoch={epoch + 1:4d} loss={loss:.5f}")

        return np.array(history)

    def predict_proba(self, x):
        return self.forward(x)["a2"]

    def predict(self, x, threshold=0.5):
        return (self.predict_proba(x) >= threshold).astype(int)


# ---------------------------------------------------------------------------
# 7-8. Evaluation, experiences et figures
# ---------------------------------------------------------------------------


def accuracy_score(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def confusion_matrix_binary(y_true, y_pred):
    y_true = y_true.ravel().astype(int)
    y_pred = y_pred.ravel().astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]])


def roc_curve_binary(y_true, y_score):
    y_true = y_true.ravel().astype(int)
    y_score = y_score.ravel()
    thresholds = np.r_[np.inf, np.sort(np.unique(y_score))[::-1], -np.inf]

    tpr_values = []
    fpr_values = []
    positives = np.sum(y_true == 1)
    negatives = np.sum(y_true == 0)

    for threshold in thresholds:
        y_pred = (y_score >= threshold).astype(int)
        matrix = confusion_matrix_binary(y_true, y_pred)
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        tpr = tp / positives if positives > 0 else 0.0
        fpr = fp / negatives if negatives > 0 else 0.0
        tpr_values.append(tpr)
        fpr_values.append(fpr)

    fpr_values = np.array(fpr_values)
    tpr_values = np.array(tpr_values)
    order = np.argsort(fpr_values)
    fpr_values = fpr_values[order]
    tpr_values = tpr_values[order]
    auc = float(np.trapezoid(tpr_values, fpr_values))
    return fpr_values, tpr_values, auc


def plot_dataset(x, y):
    plt.figure(figsize=(6, 5))
    plt.scatter(x[:, 0], x[:, 1], c=y.ravel(), cmap="coolwarm", edgecolor="black", alpha=0.8)
    plt.title("Jeu de donnees synthetique XOR")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dataset_xor.png", dpi=160)
    plt.close()


def plot_loss(history, path, title):
    plt.figure(figsize=(8, 5))
    plt.plot(history, linewidth=2)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_confusion_matrix(matrix, path):
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Matrice de confusion")
    plt.xticks([0, 1], ["Pred 0", "Pred 1"])
    plt.yticks([0, 1], ["Reel 0", "Reel 1"])

    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=13)

    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_roc(fpr, tpr, auc, path):
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"MLP, AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Hasard")
    plt.title("Courbe ROC")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def run_experiment(x_train, y_train, x_test, y_test, hidden_size, activation, learning_rate, epochs, seed):
    model = NeuralNetwork(
        input_size=x_train.shape[1],
        hidden_size=hidden_size,
        activation=activation,
        learning_rate=learning_rate,
        seed=seed,
    )
    history = model.fit(x_train, y_train, epochs=epochs)
    y_proba = model.predict_proba(x_test)
    y_pred = (y_proba >= 0.5).astype(int)
    return {
        "model": model,
        "history": history,
        "test_loss": model.compute_loss(y_test, y_proba),
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix_binary(y_test, y_pred),
        "y_proba": y_proba,
        "y_pred": y_pred,
    }


def plot_experiment_curves(results, path, title):
    plt.figure(figsize=(9, 5))
    for label, result in results.items():
        plt.plot(result["history"], linewidth=2, label=label)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    np.set_printoptions(precision=4, suppress=True)

    plot_activation_functions()

    x, y = make_noisy_xor(n_per_quadrant=120, noise=0.23, seed=7)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_ratio=0.25, seed=99)
    x_train, x_test = standardize_train_test(x_train, x_test)
    plot_dataset(x_train, y_train)

    baseline = run_experiment(
        x_train,
        y_train,
        x_test,
        y_test,
        hidden_size=8,
        activation="tanh",
        learning_rate=0.1,
        epochs=3000,
        seed=1,
    )
    plot_loss(baseline["history"], FIGURES_DIR / "loss_baseline.png", "Evolution de la loss - modele de base")

    matrix = baseline["confusion_matrix"]
    plot_confusion_matrix(matrix, FIGURES_DIR / "matrice_confusion.png")

    fpr, tpr, auc = roc_curve_binary(y_test, baseline["y_proba"])
    plot_roc(fpr, tpr, auc, FIGURES_DIR / "courbe_roc.png")

    learning_rate_results = {}
    for lr in [0.01, 0.05, 0.1, 0.5]:
        learning_rate_results[f"lr={lr}"] = run_experiment(
            x_train, y_train, x_test, y_test, 8, "tanh", lr, 1800, seed=2
        )
    plot_experiment_curves(
        learning_rate_results,
        FIGURES_DIR / "comparaison_taux_apprentissage.png",
        "Influence du taux d'apprentissage",
    )

    hidden_size_results = {}
    for hidden_size in [2, 4, 8, 16]:
        hidden_size_results[f"{hidden_size} neurones"] = run_experiment(
            x_train, y_train, x_test, y_test, hidden_size, "tanh", 0.1, 2200, seed=3
        )
    plot_experiment_curves(
        hidden_size_results,
        FIGURES_DIR / "comparaison_neurones_caches.png",
        "Influence du nombre de neurones caches",
    )

    activation_results = {}
    for activation in ["sigmoid", "tanh", "relu", "leaky_relu"]:
        activation_results[activation] = run_experiment(
            x_train, y_train, x_test, y_test, 8, activation, 0.1, 2200, seed=4
        )
    plot_experiment_curves(
        activation_results,
        FIGURES_DIR / "comparaison_activations.png",
        "Influence de la fonction d'activation",
    )

    print("=== Modele de base ===")
    print(f"Activation         : tanh")
    print(f"Neurones caches    : 8")
    print(f"Taux apprentissage : 0.1")
    print(f"Accuracy test      : {baseline['accuracy']:.4f}")
    print(f"Loss test          : {baseline['test_loss']:.4f}")
    print(f"AUC ROC            : {auc:.4f}")
    print("Matrice de confusion [[TN, FP], [FN, TP]] :")
    print(matrix)

    print("\n=== Influence du taux d'apprentissage ===")
    for label, result in learning_rate_results.items():
        print(f"{label:8s} | accuracy={result['accuracy']:.4f} | loss={result['test_loss']:.4f}")

    print("\n=== Influence du nombre de neurones caches ===")
    for label, result in hidden_size_results.items():
        print(f"{label:12s} | accuracy={result['accuracy']:.4f} | loss={result['test_loss']:.4f}")

    print("\n=== Influence de l'activation ===")
    for label, result in activation_results.items():
        print(f"{label:10s} | accuracy={result['accuracy']:.4f} | loss={result['test_loss']:.4f}")

    print(f"\nFigures enregistrees dans : {FIGURES_DIR.resolve()}")


if __name__ == "__main__":
    main()
