"""Évaluation des modèles et tableaux de résultats."""
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, ShuffleSplit

from src.modeles import MODELES, pipeline

MESURES = {
    'RMSE ($)': 'neg_root_mean_squared_error',
    'MAE ($)': 'neg_mean_absolute_error',
    'R²': 'r2',
    'RMSE log': 'neg_root_mean_squared_log_error',
}

# Séparation 80/20 du notebook (2.7) : même tirage que train_test_split(test_size=0.2, random_state=42).
SEPARATION = ShuffleSplit(n_splits=1, test_size=0.2, random_state=42)


def comparer(X, prix, modeles=MODELES, cv=5, n_jobs=-2):
    """Une ligne par modèle et par pli ; les modèles apprennent log(1 + prix)."""
    # La « grille » est la liste des modèles : tous les plis passent dans un seul groupe de processus.
    # La standardisation est recalculée sur chaque pli d'apprentissage.
    grille = GridSearchCV(pipeline(DummyRegressor()), {'regressor__modele': list(modeles.values())}, cv=cv,
                          scoring=MESURES, refit=False, n_jobs=n_jobs, error_score='raise')
    grille.fit(X, prix)
    res = grille.cv_results_
    # scikit-learn renvoie les erreurs en négatif (« plus grand = meilleur »), R² reste tel quel.
    return pd.DataFrame([
        {'Modèle': nom, 'Pli': pli + 1,
         **{m: res[f'split{pli}_test_{m}'][i] * (-1 if s.startswith('neg_') else 1) for m, s in MESURES.items()}}
        for i, nom in enumerate(modeles) for pli in range(grille.n_splits_)])


def resumer(plis):
    """Tableau Markdown par modèle : « moyenne ± écart type » (ddof=0, comme le notebook), ou la valeur si un seul pli."""
    formats = {'RMSE ($)': '{:,.0f}', 'MAE ($)': '{:,.0f}', 'R²': '{:.3f}', 'RMSE log': '{:.3f}'}
    lignes = ['| Modèle | ' + ' | '.join(MESURES) + ' |', '|---' * (len(MESURES) + 1) + '|']
    for nom, g in plis.groupby('Modèle', sort=False):
        cases = [formats[m].format(g[m].mean()) + (f' ± {formats[m].format(g[m].std(ddof=0))}' if len(g) > 1 else '')
                 for m in MESURES]
        # Notation française : 17 966 et 0,942
        lignes.append(f'| {nom} | ' + ' | '.join(cases).replace(',', ' ').replace('.', ',') + ' |')
    return '\n'.join(lignes)
