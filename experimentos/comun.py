import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import modelado as md  # noqa: E402
import preprocesamiento as pp  # noqa: E402

warnings.filterwarnings("ignore")


def datos(linea):
    crudo = pp.cargar_datos(RAIZ / "proy_diabetes_dev.csv")
    X_train_todo, X_test_todo, y_train, y_test = pp.dividir(crudo, linea)
    cols = pp.columnas_crudas(linea)
    return X_train_todo[cols], X_test_todo[cols], y_train, y_test


class MedianaPorUmbrales(BaseEstimator, RegressorMixin):
    """Estima P(Y > t) con un clasificador por umbral y devuelve la mediana de esa distribución."""

    def __init__(self, clasificador, umbrales=tuple(range(30)), nivel=0.5):
        self.clasificador = clasificador
        self.umbrales = umbrales
        self.nivel = nivel

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.umbrales_ = [t for t in self.umbrales if 0 < (y > t).mean() < 1]
        self.modelos_ = [clone(self.clasificador).fit(X, (y > t).astype(int)) for t in self.umbrales_]
        return self

    def prob_supera(self, X):
        P = np.column_stack([m.predict_proba(X)[:, 1] for m in self.modelos_])
        return np.minimum.accumulate(P, axis=1)

    def predict(self, X):
        P = self.prob_supera(X)
        k = (P > 1 - self.nivel).sum(axis=1)
        valores = np.asarray(list(self.umbrales_) + [md.DIAS_MAX], dtype=float)
        return valores[k]


class MedianaMulticlase(BaseEstimator, RegressorMixin):
    """Clasificador multiclase sobre los días (0 a 30) y mediana de la distribución predicha."""

    def __init__(self, clasificador, nivel=0.5):
        self.clasificador = clasificador
        self.nivel = nivel

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        self.modelo_ = clone(self.clasificador).fit(X, y)
        self.clases_ = np.asarray(self.modelo_.classes_, dtype=float)
        return self

    def predict(self, X):
        acum = np.cumsum(self.modelo_.predict_proba(X), axis=1)
        k = (acum < self.nivel).sum(axis=1)
        return self.clases_[np.minimum(k, len(self.clases_) - 1)]


def cv_regresion(estimador, X, y, pliegues):
    modelo = md.construir_regresion(estimador)
    inicio = time.perf_counter()
    r = md.evaluar_cv_regresion(modelo, X, y, pliegues)
    return r, time.perf_counter() - inicio
