"""Évalue les modèles sur les 292 maisons de test, puis prédit test.csv (parties 3.5 et 3.7 du notebook).

Usage : python evaluate_holdout.py   (train.csv et test.csv à côté du script ; écrit submission.csv)
"""
from pathlib import Path

import pandas as pd

from src.evaluation import SEPARATION, comparer, resumer
from src.modeles import MODELES, pipeline
from src.pretraitement import preparer

DOSSIER = Path(__file__).parent


def main():
    test = pd.read_csv(DOSSIER / 'test.csv')
    X, prix, X_final = preparer(pd.read_csv(DOSSIER / 'train.csv'), test)
    print(resumer(comparer(X, prix, cv=SEPARATION)))

    # Le meilleur modèle est ré-entraîné sur toutes les maisons dont le prix est connu.
    modele = pipeline(MODELES['Gradient Boosting']).fit(X, prix)
    pd.DataFrame({'Id': test['Id'], 'SalePrice': modele.predict(X_final)}).to_csv(DOSSIER / 'submission.csv', index=False)
    print(f'\nsubmission.csv : {len(test)} prix prédits')


if __name__ == '__main__':
    main()
