"""Compare les modèles du notebook par validation croisée à 5 plis.

Usage : python compare_models.py   (train.csv et test.csv à côté du script)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DOSSIER = Path(__file__).parent

QUALITE = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
FINITION = {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6}


def preparer(train, test):
    """Partie 2 du notebook : renvoie X (train prétraité) et le prix en dollars."""
    train = train.drop(train[(train['GrLivArea'] > 4000) & (train['SalePrice'] < 300000)].index)
    prix = train['SalePrice'].reset_index(drop=True)
    df = pd.concat([train.drop('SalePrice', axis=1), test]).reset_index(drop=True)

    # 2.1 Valeurs erronées et manquantes
    df.loc[df['GarageYrBlt'] > df['YrSold'].max(), 'GarageYrBlt'] = 2007
    df.loc[df['YearRemodAdd'] < df['YearBuilt'], 'YearRemodAdd'] = df['YearBuilt']
    cols_none = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu', 'GarageType', 'GarageFinish',
                 'GarageQual', 'GarageCond', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
                 'BsmtFinType2', 'MasVnrType']
    df[cols_none] = df[cols_none].fillna('None')
    cols_zero = ['GarageArea', 'GarageCars', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                 'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea']
    df[cols_zero] = df[cols_zero].fillna(0)
    df.loc[(df['MasVnrType'] == 'None') & (df['MasVnrArea'] > 0), 'MasVnrArea'] = 0
    df.loc[(df['MasVnrType'] != 'None') & (df['MasVnrArea'] == 0), 'MasVnrType'] = 'None'
    df['GarageYrBlt'] = df['GarageYrBlt'].fillna(df['YearBuilt'])
    df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(lambda x: x.fillna(x.median()))
    for col in ['MSZoning', 'Electrical', 'KitchenQual', 'Exterior1st', 'Exterior2nd', 'SaleType',
                'Functional', 'Utilities']:
        df[col] = df[col].fillna(df[col].mode()[0])

    # 2.2 Nouveaux attributs et encodage ordinal
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    df['TotalBath'] = df['FullBath'] + 0.5 * df['HalfBath'] + df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']
    df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']
    df['TotalPorchSF'] = (df['OpenPorchSF'] + df['EnclosedPorch'] + df['3SsnPorch'] + df['ScreenPorch']
                          + df['WoodDeckSF'])
    for col in ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual', 'FireplaceQu',
                'GarageQual', 'GarageCond']:
        df[col] = df[col].map(QUALITE)
    df['BsmtExposure'] = df['BsmtExposure'].map({'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4})
    df['BsmtFinType1'] = df['BsmtFinType1'].map(FINITION)
    df['BsmtFinType2'] = df['BsmtFinType2'].map(FINITION)
    df['GarageFinish'] = df['GarageFinish'].map({'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3})
    df['MSSubClass'] = df['MSSubClass'].astype(str)

    # 2.3 et 2.4 Sélection d'attributs et réduction de dimension
    quasi_constants = [col for col in df.columns if df[col].value_counts(normalize=True).iloc[0] > 0.98]
    df = df.drop(['Id', 'MiscVal', 'MoSold', 'YrSold'] + quasi_constants, axis=1)
    df = df.drop(['GarageArea', 'GarageYrBlt', 'YearBuilt', 'TotRmsAbvGrd', '1stFlrSF', '2ndFlrSF', 'GarageCond',
                  'FullBath', 'HalfBath', 'BsmtFullBath', 'BsmtHalfBath', 'YearRemodAdd',
                  'OpenPorchSF', 'EnclosedPorch', 'ScreenPorch', 'WoodDeckSF'], axis=1, errors='ignore')

    # 2.5 et 2.6 Asymétrie puis one-hot
    asymetrie = df.select_dtypes(include='number').skew().abs()
    cols_asym = asymetrie[asymetrie > 0.75].index
    df[cols_asym] = np.log1p(df[cols_asym])
    df = pd.get_dummies(df, dtype=int)
    if df.isnull().values.any():
        raise ValueError(f'Valeurs manquantes après prétraitement : {list(df.columns[df.isnull().any()])}')
    return df[:len(prix)], prix


# Mêmes modèles et réglages que la partie 3 du notebook, plus une référence naïve.
MODELES = {
    'Référence (moyenne)': DummyRegressor(),
    'Régression Ridge': Ridge(alpha=150),
    'Forêt aléatoire': RandomForestRegressor(n_estimators=300, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=3,
                                                   subsample=0.8, random_state=42),
}

MESURES = {
    'RMSE ($)': 'neg_root_mean_squared_error',
    'MAE ($)': 'neg_mean_absolute_error',
    'R²': 'r2',
    'RMSE log': 'neg_root_mean_squared_log_error',
}


def comparer(X, prix, modeles=MODELES, cv=5, n_jobs=-2):
    """Une ligne par modèle et par pli ; les modèles apprennent log(1 + prix)."""
    # Standardisation recalculée sur chaque pli d'apprentissage.
    pipeline = TransformedTargetRegressor(Pipeline([('echelle', StandardScaler()), ('modele', DummyRegressor())]),
                                          func=np.log1p, inverse_func=np.expm1)
    # La « grille » est la liste des modèles : tous les plis passent dans un seul groupe de processus.
    grille = GridSearchCV(pipeline, {'regressor__modele': list(modeles.values())}, cv=cv, scoring=MESURES,
                          refit=False, n_jobs=n_jobs, error_score='raise')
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


def main():
    X, prix = preparer(pd.read_csv(DOSSIER / 'train.csv'), pd.read_csv(DOSSIER / 'test.csv'))
    print(f'{X.shape[0]} maisons, {X.shape[1]} colonnes')
    plis = comparer(X, prix)
    print(resumer(plis))
    print('\nRMSE log par pli :')
    print(plis.pivot(index='Modèle', columns='Pli', values='RMSE log').loc[list(MODELES)].round(4).to_string())


if __name__ == '__main__':
    main()
