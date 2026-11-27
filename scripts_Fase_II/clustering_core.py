"""Extensiones del Pipeline docente; aglomerativo no implementa predict."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import pairwise_distances

class DistanciasEntreFilas(TransformerMixin, BaseEstimator):
    def __init__(self, metric='cosine'):
        self.metric = metric

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        distances = pairwise_distances(X, metric=self.metric)
        distances = (distances + distances.T) / 2
        np.fill_diagonal(distances, 0)
        return np.maximum(distances, 0)

def espacio_modelo(pipe, values):
    """Espacio de características, excluyendo matriz de distancias aglomerativa."""
    end = -2 if 'distancias' in pipe.named_steps else -1
    return pipe[:end].transform(values)

def centroides(X, labels):
    return np.vstack([np.asarray(X[labels == c].mean(axis=0)).ravel() for c in range(max(labels)+1)])

def asignar_aproximado(X, centros, metric):
    return pairwise_distances(X, centros, metric=metric).argmin(axis=1)
