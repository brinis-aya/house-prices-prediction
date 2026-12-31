"""Évaluation des modèles et tableaux de résultats."""
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV

from src.modeles import MODELES, pipeline

MESURES = {
    'RMSE ($)': 'neg_root_mean_squared_error',
    'MAE ($)': 'neg_mean_absolute_error',
    'R²': 'r2',
    'RMSE log': 'neg_root_mean_squared_log_error',
}


def comparer(X, prix, modeles=MODELES, cv=5, n_jobs=-2):
    """Une ligne par modèle et par pli ; les modèles apprennent log(1 + prix)."""
    # La « grille » est la liste des modèles : tous les plis passent dans un seul groupe de processus.
    # La standardisation est recalculée sur chaque pli d'apprentissage.
    grille = GridSearchCV(pipeline(DummyRegressor()), {'regressor__modele': list(modeles.values())}, cv=cv,
                          scoring=MESURES, refit=False, n_jobs=n_jobs, error_score='raise')
    res = grille.fit(X, prix).cv_results_
    # scikit-learn renvoie les erreurs en négatif (« plus grand = meilleur »), R² reste tel quel.
    return pd.DataFrame([
        {'Modèle': nom, 'Pli': pli + 1,
         **{m: res[f'split{pli}_test_{m}'][i] * (-1 if s.startswith('neg_') else 1) for m, s in MESURES.items()}}
        for i, nom in enumerate(modeles) for pli in range(cv)])


def resumer(plis):
    """Tableau Markdown « moyenne ± écart type » par modèle (ddof=0, comme le notebook)."""
    formats = {'RMSE ($)': '{:,.0f}', 'MAE ($)': '{:,.0f}', 'R²': '{:.3f}', 'RMSE log': '{:.3f}'}
    lignes = ['| Modèle | ' + ' | '.join(MESURES) + ' |', '|---' * (len(MESURES) + 1) + '|']
    for nom, g in plis.groupby('Modèle', sort=False):
        cases = [f'{formats[m].format(g[m].mean())} ± {formats[m].format(g[m].std(ddof=0))}' for m in MESURES]
        # Notation française : 17 966 et 0,942
        lignes.append(f'| {nom} | ' + ' | '.join(cases).replace(',', ' ').replace('.', ',') + ' |')
    return '\n'.join(lignes)
