# Rapport - Réseau de neurones multicouche avec NumPy et Matplotlib

## 1. Introduction

L'objectif de ce travail pratique est de concevoir un réseau de neurones multicouche à partir de zéro, sans utiliser de bibliothèque de deep learning comme TensorFlow, PyTorch ou Keras. Le but principal est de comprendre les mécanismes fondamentaux de l'apprentissage profond : fonctions d'activation, propagation avant, calcul de l'erreur, rétropropagation du gradient et mise à jour des paramètres.

Le modèle étudié est un réseau simple de classification binaire :

```text
Entrée -> Couche cachée -> Sortie
```

Le réseau est entraîné sur un jeu de données synthétique de type XOR. Ce problème est intéressant car il n'est pas linéairement séparable : un modèle linéaire simple ne peut pas le résoudre correctement, alors qu'un réseau avec une couche cachée peut apprendre une frontière de décision non linéaire.

## 2. Fonctions d'activation

Les fonctions d'activation introduisent de la non-linéarité dans le réseau. Sans elles, une succession de couches linéaires resterait équivalente à une seule transformation linéaire.

### 2.1 Sigmoid

La fonction sigmoid transforme une valeur réelle en une valeur comprise entre 0 et 1 :

```text
sigmoid(x) = 1 / (1 + exp(-x))
```

Elle est souvent utilisée en sortie pour une classification binaire, car sa sortie peut être interprétée comme une probabilité. Son inconvénient principal est la saturation : pour de grandes valeurs positives ou négatives, son gradient devient très faible.

### 2.2 Tanh

La fonction tangente hyperbolique produit une valeur entre -1 et 1 :

```text
tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
```

Elle est centrée autour de zéro, ce qui peut faciliter l'entraînement par rapport à sigmoid dans les couches cachées.

### 2.3 ReLU

La fonction ReLU conserve les valeurs positives et met les valeurs négatives à zéro :

```text
ReLU(x) = max(0, x)
```

Elle est simple, efficace, et réduit le problème de disparition du gradient pour les valeurs positives. Elle peut cependant produire des neurones inactifs lorsque leur sortie reste toujours négative.

### 2.4 Leaky ReLU

Leaky ReLU garde une petite pente pour les valeurs négatives :

```text
LeakyReLU(x) = x si x > 0, sinon alpha * x
```

Dans le code, `alpha = 0.01`. Cette variante limite le risque de neurones totalement inactifs.

Les figures suivantes sont générées par le script :

![Comparaison des activations](figures/activations_comparaison.png)

![Grille 2x2 des activations](figures/activations_grille_2x2.png)

## 3. Jeu de données synthétique

Le jeu de données utilisé est une version bruitée du problème XOR en deux dimensions. Les points sont générés autour de quatre centres :

```text
(-1, -1) -> classe 0
(-1,  1) -> classe 1
( 1, -1) -> classe 1
( 1,  1) -> classe 0
```

Un bruit gaussien est ajouté pour rendre le problème plus réaliste. Les données sont ensuite mélangées, séparées en ensemble d'entraînement et ensemble de test, puis standardisées à partir des statistiques de l'ensemble d'entraînement.

![Jeu de données XOR](figures/dataset_xor.png)

## 4. Architecture du réseau

L'architecture implémentée est un réseau à une couche cachée :

```text
X -> Z1 -> A1 -> Z2 -> A2
```

avec :

```text
Z1 = XW1 + b1
A1 = activation(Z1)
Z2 = A1W2 + b2
A2 = sigmoid(Z2)
```

`A2` représente la probabilité prédite d'appartenir à la classe 1. Le seuil de classification choisi est `0.5`.

Les paramètres appris sont :

- `W1`, matrice de poids entre l'entrée et la couche cachée ;
- `b1`, biais de la couche cachée ;
- `W2`, matrice de poids entre la couche cachée et la sortie ;
- `b2`, biais de sortie.

## 5. Fonction de coût

Pour la classification binaire, la fonction de coût utilisée est la binary cross-entropy :

```text
L = - moyenne( y log(y_pred) + (1 - y) log(1 - y_pred) )
```

Cette fonction pénalise fortement les prédictions confiantes mais incorrectes. Elle est adaptée à une sortie sigmoid.

## 6. Rétropropagation

La rétropropagation calcule les gradients de la fonction de coût par rapport aux paramètres du réseau. Avec une sortie sigmoid et une binary cross-entropy, le gradient de la sortie se simplifie :

```text
dZ2 = A2 - Y
```

Les gradients sont ensuite calculés comme suit :

```text
dW2 = A1.T dZ2 / m
db2 = somme(dZ2) / m
dA1 = dZ2 W2.T
dZ1 = dA1 * activation_derivative(Z1)
dW1 = X.T dZ1 / m
db1 = somme(dZ1) / m
```

Les paramètres sont mis à jour par descente de gradient :

```text
W = W - learning_rate * dW
b = b - learning_rate * db
```

## 7. Résultats du modèle de base

Le modèle de base utilise :

- activation cachée : `tanh` ;
- nombre de neurones cachés : `8` ;
- taux d'apprentissage : `0.1` ;
- nombre d'époques : `3000`.

Résultats obtenus sur l'ensemble de test :

| Métrique | Valeur |
|---|---:|
| Accuracy | 1.0000 |
| Loss test | 0.0046 |
| AUC ROC | 1.0000 |

Matrice de confusion :

```text
[[57, 0],
 [ 0, 63]]
```

Cela signifie que le modèle a correctement classé tous les exemples de test dans cette exécution.

![Loss du modèle de base](figures/loss_baseline.png)

![Matrice de confusion](figures/matrice_confusion.png)

![Courbe ROC](figures/courbe_roc.png)

## 8. Influence du taux d'apprentissage

Le taux d'apprentissage contrôle la taille des pas effectués lors de la descente de gradient.

| Taux d'apprentissage | Accuracy | Loss test |
|---:|---:|---:|
| 0.01 | 0.7000 | 0.6513 |
| 0.05 | 1.0000 | 0.0378 |
| 0.10 | 1.0000 | 0.0141 |
| 0.50 | 1.0000 | 0.0020 |

Un taux trop faible ralentit fortement l'apprentissage. Dans cette expérience, `0.01` n'a pas assez convergé avec le nombre d'époques choisi. Les valeurs `0.05`, `0.1` et `0.5` donnent de très bons résultats. Sur d'autres jeux de données, un taux trop élevé pourrait rendre l'entraînement instable.

![Influence du taux d'apprentissage](figures/comparaison_taux_apprentissage.png)

## 9. Influence du nombre de neurones cachés

Le nombre de neurones cachés contrôle la capacité du modèle. Un nombre trop faible peut empêcher le réseau de représenter une frontière de décision suffisamment complexe. Un nombre trop grand peut augmenter le risque de surapprentissage, surtout avec peu de données.

| Neurones cachés | Accuracy | Loss test |
|---:|---:|---:|
| 2 | 1.0000 | 0.0234 |
| 4 | 1.0000 | 0.0143 |
| 8 | 1.0000 | 0.0061 |
| 16 | 1.0000 | 0.0055 |

Sur ce problème XOR bruité, même 2 neurones peuvent suffire dans cette exécution. Cependant, les pertes diminuent avec davantage de neurones, ce qui indique des probabilités de classification plus confiantes.

![Influence du nombre de neurones cachés](figures/comparaison_neurones_caches.png)

## 10. Influence de la fonction d'activation

Les fonctions d'activation testées dans la couche cachée sont `sigmoid`, `tanh`, `relu` et `leaky_relu`.

| Activation | Accuracy | Loss test |
|---|---:|---:|
| sigmoid | 1.0000 | 0.0673 |
| tanh | 1.0000 | 0.0068 |
| relu | 1.0000 | 0.0034 |
| leaky_relu | 1.0000 | 0.0034 |

Toutes les activations réussissent le problème dans cette configuration. Cependant, sigmoid converge avec une perte plus élevée. Tanh, ReLU et Leaky ReLU donnent des prédictions plus confiantes. ReLU et Leaky ReLU sont particulièrement efficaces ici grâce à leur gradient plus direct pour les activations positives.

![Influence des activations](figures/comparaison_activations.png)

## 11. Conclusion

Ce travail montre qu'un réseau de neurones simple, écrit uniquement avec NumPy, permet de résoudre un problème non linéaire comme XOR. L'implémentation manuelle rend visibles les étapes essentielles : calcul des activations, calcul de la perte, propagation du gradient et mise à jour des poids.

Les expériences montrent aussi que les hyperparamètres influencent fortement l'apprentissage. Le taux d'apprentissage agit sur la vitesse et la stabilité de convergence. Le nombre de neurones cachés agit sur la capacité du modèle. Le choix de la fonction d'activation modifie la qualité du gradient et donc la vitesse d'apprentissage.

Le modèle final obtient une accuracy de 100 % sur le test dans cette exécution, avec une matrice de confusion parfaite et une AUC ROC égale à 1. Cela confirme que l'architecture à une couche cachée est suffisante pour apprendre la structure XOR générée.

## 12. Fichiers livrés

- `mlp_numpy_xor.py` : code Python commenté.
- `requirements.txt` : dépendances minimales.
- `figures/` : figures générées automatiquement.
- `rapport_mlp_numpy.md` : présent rapport.
- `presentation_mlp_numpy.md` : support de présentation.

