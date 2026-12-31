import numpy as np
import pandas as pd
import pytest

from src.pretraitement import preparer

NOTES = ['Fa', 'TA', 'Gd', 'Ex']
NOMBRES = ['LotFrontage', 'LotArea', 'OverallQual', 'GrLivArea', 'MasVnrArea', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF',
           'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'GarageArea', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch',
           'ScreenPorch', 'WoodDeckSF', 'MiscVal']
PETITS_NOMBRES = ['FullBath', 'HalfBath', 'BsmtFullBath', 'BsmtHalfBath', 'GarageCars', 'TotRmsAbvGrd', 'MoSold']
QUALITES = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual',
            'GarageCond', 'PoolQC']
NOMINAUX = ['MSZoning', 'Electrical', 'Exterior1st', 'Exterior2nd', 'SaleType', 'Functional', 'Utilities',
            'MiscFeature', 'Alley', 'Fence', 'GarageType', 'MasVnrType', 'Neighborhood']


def maisons(n, premier_id, rng):
    """Maisons fictives : mêmes colonnes que Kaggle pour tout ce que le prétraitement utilise."""
    df = pd.DataFrame({'Id': range(premier_id, premier_id + n), 'MSSubClass': rng.choice([20, 60], n)})
    for col in NOMBRES:
        df[col] = rng.integers(1, 2000, n).astype(float)
    for col in PETITS_NOMBRES:
        df[col] = rng.integers(0, 4, n)
    for col in QUALITES:
        df[col] = rng.choice(NOTES, n)
    for col in NOMINAUX:
        df[col] = rng.choice(['A', 'B'], n)
    df['BsmtExposure'] = rng.choice(['No', 'Mn', 'Av', 'Gd'], n)
    df['BsmtFinType1'] = df['BsmtFinType2'] = rng.choice(['Unf', 'Rec', 'GLQ'], n)
    df['GarageFinish'] = rng.choice(['Unf', 'RFn', 'Fin'], n)
    df['YearBuilt'] = rng.integers(1950, 2000, n)
    df['YearRemodAdd'] = df['YearBuilt'] + 5
    df['GarageYrBlt'] = df['YearBuilt'].astype(float)
    df['YrSold'] = rng.integers(2006, 2011, n)
    return df


@pytest.fixture
def donnees():
    rng = np.random.default_rng(0)
    train = maisons(40, 1, rng)
    train['SalePrice'] = np.arange(40) * 1000 + 100000
    return train, maisons(20, 41, rng)


def test_lignes_et_colonnes(donnees):
    X, prix, X_final = preparer(*donnees)
    assert (len(X), len(prix), len(X_final)) == (40, 40, 20)
    assert list(X.columns) == list(X_final.columns)
    assert not {'Id', 'SalePrice'} & set(X.columns)
    assert all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)


def test_grande_maison_bon_marche_retiree(donnees):
    train, test = donnees
    train.loc[3, 'GrLivArea'] = 5000  # vendue 103 000 $ : aberrante
    train.loc[5, ['GrLivArea', 'SalePrice']] = [5000, 700000]  # chère elle aussi : gardée
    X, prix, _ = preparer(train, test)
    assert len(X) == len(prix) == 39
    assert 103000 not in prix.values and 700000 in prix.values
    assert list(prix.index) == list(X.index)


def test_valeurs_manquantes(donnees):
    train, test = donnees
    train.loc[0, ['BsmtQual', 'GarageType', 'LotFrontage', 'GarageCars', 'KitchenQual']] = np.nan
    test.loc[0, ['MSZoning', 'BsmtQual', 'TotalBsmtSF', 'GarageYrBlt']] = np.nan
    X, _, X_final = preparer(train, test)
    assert not X.isnull().values.any() and not X_final.isnull().values.any()
    assert X.loc[0, 'GarageType_None'] == 1  # NA = pas de garage, pas une valeur inconnue
    assert X.loc[0, 'BsmtQual'] == X_final.iloc[0]['BsmtQual'] == 0  # pas de sous-sol : sous la note la plus basse


def test_donnees_d_origine_non_modifiees(donnees):
    copies = [df.copy() for df in donnees]
    preparer(*donnees)
    for df, copie in zip(donnees, copies):
        pd.testing.assert_frame_equal(df, copie)
