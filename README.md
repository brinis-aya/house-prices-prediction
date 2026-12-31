# Prédiction des prix immobiliers — projet de Data Mining

Projet du module *Fouille de données* (Master 2 Ingénierie des Systèmes d'Information, Université de Mostaganem, 2026-2027).
Prédiction du prix de vente de maisons (dataset *House Prices*, Ames, Iowa) par apprentissage automatique (régression).

👉 Ouvrir le notebook : [`Projet_Data_Mining_House_Prices.ipynb`](Projet_Data_Mining_House_Prices.ipynb) (exécuté, graphiques inclus).

## Contenu

1. **Exploration** : types, valeurs manquantes, statistiques descriptives, 11 visualisations (distribution du prix, corrélations, quartiers, qualité…).
2. **Prétraitement** : valeurs aberrantes et incohérentes, imputation guidée par `data_description.txt`, encodage ordinal / one-hot, nouvelles variables (`TotalSF`…), correction de l'asymétrie, standardisation.
3. **Prédiction** : trois méthodes comparées sur 292 maisons de test (cible `log(SalePrice)`).

## Résultats

### Sur les 292 maisons de test (notebook et `evaluate_holdout.py`)

| Modèle | RMSE ($) | MAE ($) | R² | RMSE log (CV 5 plis) |
|---|---|---|---|---|
| Référence (moyenne) | 75 775 | 57 012 | -0,039 | 0,399 |
| Régression Ridge (α = 150) | 20 515 | 14 692 | 0,924 | 0,117 |
| Forêt aléatoire (300 arbres) | 23 118 | 16 063 | 0,903 | 0,134 |
| **Gradient Boosting** (500 arbres) | **17 966** | **12 825** | **0,942** | **0,115** |

La dernière colonne vient de la validation croisée ; `evaluate_holdout.py` affiche à la place la RMSE log sur les 292 maisons (0,116, 0,141 et 0,117 pour les trois modèles).

### Validation croisée à 5 plis (`compare_models.py`)

Chaque modèle est entraîné 5 fois sur 4/5 des 1 458 maisons et évalué sur le 1/5 restant (moyenne ± écart type des 5 plis).
La référence prédit la même valeur pour toutes les maisons : la moyenne des log-prix.

| Modèle | RMSE ($) | MAE ($) | R² | RMSE log |
|---|---|---|---|---|
| Référence (moyenne) | 80 531 ± 6 145 | 55 684 ± 3 278 | -0,034 ± 0,015 | 0,399 ± 0,016 |
| Régression Ridge | 23 642 ± 3 006 | 14 571 ± 1 025 | 0,911 ± 0,013 | 0,117 ± 0,007 |
| Forêt aléatoire | 26 016 ± 2 983 | 16 681 ± 1 048 | 0,892 ± 0,016 | 0,134 ± 0,004 |
| **Gradient Boosting** | **21 652 ± 2 537** | **14 172 ± 1 140** | **0,925 ± 0,010** | **0,115 ± 0,008** |

- Le classement est le même que sur les 292 maisons de test, mais la RMSE y est plus élevée pour les trois modèles : la séparation 80/20 du notebook était plutôt favorable.
- Le Gradient Boosting devance Ridge sur 4 plis sur 5 (RMSE log), avec un écart moyen (0,002) plus petit que la variation d'un pli à l'autre : les deux modèles sont très proches.
- Limite : l'imputation, le choix des variables à transformer et l'encodage sont calculés une seule fois sur `train.csv` + `test.csv` (sans le prix), et α = 150 a été choisi sur des maisons qui servent aussi aux plis. Les scores peuvent donc être légèrement optimistes ; seule la standardisation est refaite à chaque pli.

## Organisation du code

Le notebook reste le rapport complet et s'exécute seul. Son prétraitement et ses modèles sont repris dans `src/` pour être utilisés sans Jupyter :

| Fichier | Rôle |
|---|---|
| `src/pretraitement.py` | Partie 2 : nettoyage, nouvelles variables, encodage |
| `src/modeles.py` | Partie 3 : les trois modèles et leurs réglages, plus la référence |
| `src/evaluation.py` | Validation croisée, séparation 80/20 et tableaux de résultats |
| `evaluate_holdout.py` | Tableau des 292 maisons de test, puis prix de `test.csv` dans `submission.csv` |
| `compare_models.py` | Tableau de la validation croisée |

L'exploration (partie 1), les graphiques et le choix de α restent dans le notebook.

## Exécuter

Les données ne sont pas redistribuées (règles Kaggle). Télécharger `train.csv` et `test.csv` depuis
[Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data), les placer à côté du notebook, puis :

```bash
pip install -r requirements.txt
jupyter notebook Projet_Data_Mining_House_Prices.ipynb
```

Sans le notebook : évaluation sur les maisons de test (remplace `submission.csv`), validation croisée (environ une minute), puis les tests, qui n'ont pas besoin des données Kaggle :

```bash
python evaluate_holdout.py
python compare_models.py
pytest
```

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook
