# Prédiction des prix immobiliers — projet de Data Mining

Projet du module *Fouille de données* (Master 2 Ingénierie des Systèmes d'Information, Université de Mostaganem, 2026-2027).
Prédiction du prix de vente de maisons (dataset *House Prices*, Ames, Iowa) par apprentissage automatique (régression).

👉 Ouvrir le notebook : [`Projet_Data_Mining_House_Prices.ipynb`](Projet_Data_Mining_House_Prices.ipynb) (exécuté, graphiques inclus).

## Contenu

1. **Exploration** : types, valeurs manquantes, statistiques descriptives, 11 visualisations (distribution du prix, corrélations, quartiers, qualité…).
2. **Prétraitement** : valeurs aberrantes et incohérentes, imputation guidée par `data_description.txt`, encodage ordinal / one-hot, nouvelles variables (`TotalSF`…), correction de l'asymétrie, standardisation.
3. **Prédiction** : trois méthodes comparées sur 292 maisons de test (cible `log(SalePrice)`).

## Résultats

### Sur les 292 maisons de test (notebook)

| Modèle | RMSE ($) | MAE ($) | R² | RMSE log (CV 5 plis) |
|---|---|---|---|---|
| Régression Ridge (α = 150) | 20 515 | 14 692 | 0,924 | 0,117 |
| Forêt aléatoire (300 arbres) | 23 118 | 16 063 | 0,903 | 0,134 |
| **Gradient Boosting** (500 arbres) | **17 966** | **12 825** | **0,942** | **0,115** |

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

## Exécuter

Les données ne sont pas redistribuées (règles Kaggle). Télécharger `train.csv` et `test.csv` depuis
[Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data), les placer à côté du notebook, puis :

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Projet_Data_Mining_House_Prices.ipynb
```

Validation croisée seule (environ une minute), puis les tests, qui n'ont pas besoin des données Kaggle :

```bash
python compare_models.py
pip install pytest
pytest
```

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook
