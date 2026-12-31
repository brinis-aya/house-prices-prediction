"""Prétraitement des données (partie 2 du notebook)."""
import numpy as np
import pandas as pd

QUALITE = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
FINITION = {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6}


def preparer(train, test):
    """Partie 2 du notebook : renvoie X (train prétraité), le prix en dollars et X_final (test prétraité)."""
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
    return df[:len(prix)], prix, df[len(prix):]
