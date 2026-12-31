"""Modèles comparés (partie 3 du notebook)."""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Mêmes modèles et réglages que la partie 3 du notebook, plus une référence naïve.
MODELES = {
    'Référence (moyenne)': DummyRegressor(),
    'Régression Ridge': Ridge(alpha=150),
    'Forêt aléatoire': RandomForestRegressor(n_estimators=300, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=3,
                                                   subsample=0.8, random_state=42),
}


def pipeline(modele):
    """Standardise les attributs et apprend log(1 + prix) ; prédit directement en dollars."""
    return TransformedTargetRegressor(Pipeline([('echelle', StandardScaler()), ('modele', modele)]),
                                      func=np.log1p, inverse_func=np.expm1)
