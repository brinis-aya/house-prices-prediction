"""Compare les modèles du notebook par validation croisée à 5 plis.

Usage : python compare_models.py   (train.csv et test.csv à côté du script)
"""
from pathlib import Path

import pandas as pd

from src.evaluation import comparer, resumer
from src.modeles import MODELES
from src.pretraitement import preparer

DOSSIER = Path(__file__).parent


def main():
    X, prix, _ = preparer(pd.read_csv(DOSSIER / 'train.csv'), pd.read_csv(DOSSIER / 'test.csv'))
    print(f'{X.shape[0]} maisons, {X.shape[1]} colonnes')
    plis = comparer(X, prix)
    print(resumer(plis))
    print('\nRMSE log par pli :')
    print(plis.pivot(index='Modèle', columns='Pli', values='RMSE log').loc[list(MODELES)].round(4).to_string())


if __name__ == '__main__':
    main()
