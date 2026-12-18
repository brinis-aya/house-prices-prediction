# Prédiction des prix immobiliers — projet de Data Mining

Projet du module *Fouille de données* (Master 2 Ingénierie des Systèmes d'Information, Université de Mostaganem, 2026-2027).
Prédiction du prix de vente de maisons (dataset *House Prices*, Ames, Iowa) par apprentissage automatique (régression).

👉 Ouvrir le notebook : [`Projet_Data_Mining_House_Prices.ipynb`](Projet_Data_Mining_House_Prices.ipynb) (exécuté, graphiques inclus).

## Contenu

1. **Exploration** : types, valeurs manquantes, statistiques descriptives, 11 visualisations (distribution du prix, corrélations, quartiers, qualité…).
2. **Prétraitement** : valeurs aberrantes et incohérentes, imputation guidée par `data_description.txt`, encodage ordinal / one-hot, nouvelles variables (`TotalSF`…), correction de l'asymétrie, standardisation.
3. **Prédiction** : trois méthodes comparées sur 292 maisons de test (cible `log(SalePrice)`).

## Résultats

| Modèle | RMSE ($) | MAE ($) | R² | RMSE log (CV 5 plis) |
|---|---|---|---|---|
| Régression Ridge (α = 150) | 20 515 | 14 692 | 0,924 | 0,117 |
| Forêt aléatoire (300 arbres) | 23 118 | 16 063 | 0,903 | 0,134 |
| **Gradient Boosting** (500 arbres) | **17 966** | **12 825** | **0,942** | **0,115** |

## Exécuter

Les données ne sont pas redistribuées (règles Kaggle). Télécharger `train.csv` et `test.csv` depuis
[Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data), les placer à côté du notebook, puis :

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Projet_Data_Mining_House_Prices.ipynb
```

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook
