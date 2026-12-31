import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from src.evaluation import MESURES, SEPARATION, comparer, resumer
from src.modeles import pipeline


@pytest.fixture(scope='module')
def plis():
    # Données synthétiques : les CSV de Kaggle ne sont pas dans le dépôt.
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=['a', 'b', 'c'])
    prix = np.expm1(12 + 0.3 * X['a'] + rng.normal(scale=0.01, size=100))
    return comparer(X, prix, {'naïf': DummyRegressor(), 'ridge': Ridge(alpha=0.1)}, n_jobs=1)


def test_une_ligne_par_modele_et_par_pli(plis):
    assert plis.groupby('Modèle')['Pli'].apply(list).to_dict() == {'naïf': [1, 2, 3, 4, 5], 'ridge': [1, 2, 3, 4, 5]}


def test_signes_et_classement(plis):
    moyennes = plis.groupby('Modèle')[list(MESURES)].mean()
    assert (moyennes[['RMSE ($)', 'MAE ($)', 'RMSE log']] > 0).all().all()
    assert moyennes.loc['naïf', 'R²'] < 0.1  # le signe de R² n'est pas inversé
    assert moyennes.loc['ridge', 'R²'] > 0.99
    # Le bruit simulé vaut 0,01 en log : l'erreur doit être du même ordre.
    assert moyennes.loc['ridge', 'RMSE log'] == pytest.approx(0.01, rel=0.3)


def test_tableau_en_notation_francaise():
    plis = pd.DataFrame({'Modèle': ['m', 'm'], 'Pli': [1, 2], 'RMSE ($)': [20000, 22000], 'MAE ($)': [1500, 1500],
                         'R²': [0.9, 0.92], 'RMSE log': [0.1, 0.12]})
    assert resumer(plis).splitlines()[-1] == '| m | 21 000 ± 1 000 | 1 500 ± 0 | 0,910 ± 0,010 | 0,110 ± 0,010 |'


def test_separation_identique_au_notebook():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(50, 2)), columns=['a', 'b'])
    prix = np.exp(12 + X['a'])
    X_app, X_test, prix_app, prix_test = train_test_split(X, prix, test_size=0.2, random_state=42)
    attendu = mean_absolute_error(prix_test, pipeline(Ridge()).fit(X_app, prix_app).predict(X_test))
    ligne, = comparer(X, prix, {'ridge': Ridge()}, cv=SEPARATION, n_jobs=1).to_dict('records')
    assert ligne['MAE ($)'] == pytest.approx(attendu)


def test_tableau_sans_ecart_type_pour_un_seul_pli():
    plis = pd.DataFrame({'Modèle': ['m'], 'Pli': [1], 'RMSE ($)': [17966], 'MAE ($)': [12825], 'R²': [0.942],
                         'RMSE log': [0.1]})
    assert resumer(plis).splitlines()[-1] == '| m | 17 966 | 12 825 | 0,942 | 0,100 |'
