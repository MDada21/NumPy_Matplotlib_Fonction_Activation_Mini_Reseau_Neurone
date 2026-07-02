# Présentation - Mini réseau de neurones avec NumPy

## 1. Objectif

- Implémenter un réseau de neurones sans framework de deep learning.
- Utiliser uniquement NumPy pour les calculs.
- Utiliser Matplotlib pour les visualisations.
- Comprendre forward propagation, backpropagation et descente de gradient.

Durée cible : 5 à 10 minutes.

## 2. Problème étudié

- Classification binaire sur un jeu de données XOR bruité.
- Deux variables d'entrée : `x1`, `x2`.
- Deux classes : `0` et `1`.
- Problème non linéairement séparable.

Figure à montrer : `figures/dataset_xor.png`

## 3. Fonctions d'activation

- Sigmoid : sortie entre 0 et 1, utile en sortie binaire.
- Tanh : sortie entre -1 et 1, centrée autour de zéro.
- ReLU : simple et efficace, mais risque de neurones inactifs.
- Leaky ReLU : garde une petite pente pour les valeurs négatives.

Figures à montrer :

- `figures/activations_comparaison.png`
- `figures/activations_grille_2x2.png`

## 4. Architecture du réseau

```text
Entrée -> Couche cachée -> Sortie
```

Formules :

```text
Z1 = XW1 + b1
A1 = activation(Z1)
Z2 = A1W2 + b2
A2 = sigmoid(Z2)
```

La sortie `A2` représente la probabilité de la classe 1.

## 5. Apprentissage

- Fonction de coût : binary cross-entropy.
- Algorithme : descente de gradient.
- Backpropagation :
  - calcul de l'erreur en sortie ;
  - propagation vers la couche cachée ;
  - calcul des gradients ;
  - mise à jour des poids et biais.

## 6. Modèle de base

Configuration :

- activation cachée : `tanh` ;
- neurones cachés : `8` ;
- learning rate : `0.1` ;
- époques : `3000`.

Résultats :

- accuracy test : `1.0000` ;
- loss test : `0.0046` ;
- AUC ROC : `1.0000`.

Figures :

- `figures/loss_baseline.png`
- `figures/matrice_confusion.png`
- `figures/courbe_roc.png`

## 7. Influence du taux d'apprentissage

Résultats :

| Learning rate | Accuracy | Loss |
|---:|---:|---:|
| 0.01 | 0.7000 | 0.6513 |
| 0.05 | 1.0000 | 0.0378 |
| 0.10 | 1.0000 | 0.0141 |
| 0.50 | 1.0000 | 0.0020 |

Idée clé : un taux trop faible ralentit la convergence.

Figure : `figures/comparaison_taux_apprentissage.png`

## 8. Influence des neurones cachés

Résultats :

| Neurones | Accuracy | Loss |
|---:|---:|---:|
| 2 | 1.0000 | 0.0234 |
| 4 | 1.0000 | 0.0143 |
| 8 | 1.0000 | 0.0061 |
| 16 | 1.0000 | 0.0055 |

Idée clé : plus de neurones augmentent la capacité, mais peuvent aussi augmenter le risque de surapprentissage.

Figure : `figures/comparaison_neurones_caches.png`

## 9. Influence de l'activation

Résultats :

| Activation | Accuracy | Loss |
|---|---:|---:|
| sigmoid | 1.0000 | 0.0673 |
| tanh | 1.0000 | 0.0068 |
| relu | 1.0000 | 0.0034 |
| leaky_relu | 1.0000 | 0.0034 |

Idée clé : toutes les activations apprennent XOR ici, mais sigmoid converge avec une perte plus élevée.

Figure : `figures/comparaison_activations.png`

## 10. Conclusion

- Le réseau à une couche cachée apprend une relation non linéaire.
- La backpropagation permet d'ajuster automatiquement les poids.
- Les hyperparamètres changent fortement la vitesse et la qualité d'apprentissage.
- NumPy suffit pour comprendre les bases d'un réseau de neurones.

Phrase de clôture possible :

> Ce TP montre que les principes d'un réseau de neurones sont accessibles avec des opérations matricielles simples, avant même d'utiliser des frameworks spécialisés.

