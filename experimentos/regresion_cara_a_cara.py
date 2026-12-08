"""Cara a cara entre el modelo final de regresión y la mejor alternativa de `experimentos/`, con
los datos limpios (IMC > 70 a nulo) y las mismas 25 particiones (CV 5 × 5) que el notebook 04.
La decisión se toma solo con la validación cruzada; el test no se usa aquí:

- la distribución de los días (modelo final, notebook 04);
- la mediana por umbrales (alternativa del 5 de diciembre).

Uso, desde la raíz del repositorio (unos 3 minutos con 4 núcleos; solo usa las librerías
del proyecto):

    python experimentos/regresion_cara_a_cara.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import modelado as md  # noqa: E402
import preprocesamiento as pp  # noqa: E402

warnings.filterwarnings("ignore")
LINEA = "regresion"


class MedianaPorUmbrales(BaseEstimator, RegressorMixin):
    """Mediana de los días con un clasificador por cada umbral t = 0..29 (alternativa del 5 de diciembre).

    Cada clasificador estima P(días > t). La curva se obliga a no subir y se predice el
    primer t en el que baja de 0,5, es decir, la mediana de la distribución del paciente.
    """

    def __init__(self, clasificador: Any, umbrales: tuple = tuple(range(md.DIAS_MAX)), nivel: float = 0.5):
        self.clasificador = clasificador
        self.umbrales = umbrales
        self.nivel = nivel

    def fit(self, X, y) -> "MedianaPorUmbrales":
        """Entrena un clasificador por umbral (solo los umbrales con las dos clases en `y`)."""
        y = np.asarray(y, dtype=float)
        self.umbrales_ = [t for t in self.umbrales if 0 < (y > t).mean() < 1]
        self.clasificadores_ = [clone(self.clasificador).fit(X, (y > t).astype(int)) for t in self.umbrales_]
        return self

    def predict(self, X) -> np.ndarray:
        """Primer umbral en el que P(días > t) baja de 1 - nivel (30 si no baja nunca)."""
        P = np.column_stack([c.predict_proba(X)[:, 1] for c in self.clasificadores_])
        P = np.minimum.accumulate(P, axis=1)
        k = (P > 1 - self.nivel).sum(axis=1)
        return np.asarray(list(self.umbrales_) + [md.DIAS_MAX], dtype=float)[k]


def main() -> None:
    # 1. Mismos datos, columnas y particiones que el notebook 04
    crudo = pp.cargar_datos()
    X_train_todo, _, y_train, _ = pp.dividir(crudo, LINEA)
    X_train = X_train_todo[pp.columnas_crudas(LINEA)]
    pliegues = md.validacion_cruzada_regresion(y_train, repeticiones=5)

    # 2. Los dos modelos, cada uno con su configuración final
    modelos = {
        "Distribución de los días (final)": md.construir_final(LINEA),
        "Mediana por umbrales (alternativa)": md.construir_regresion(MedianaPorUmbrales(md.gradient_boosting())),
    }

    # 3. MAE en las 25 particiones
    mae = {}
    for nombre, modelo in modelos.items():
        mae[nombre] = md.evaluar_cv_regresion(modelo, X_train, y_train, pliegues, n_jobs=-1)["MAE"].to_numpy()
        print(f"{nombre}: MAE CV {mae[nombre].mean():.4f} ± {mae[nombre].std(ddof=1):.4f}", flush=True)
    final, alternativa = mae.values()
    diferencia = final - alternativa
    print(f"La distribución de los días gana en {(diferencia < 0).sum()} de {len(diferencia)} particiones; "
          f"diferencia media {diferencia.mean():+.4f} días (de {diferencia.min():+.4f} a {diferencia.max():+.4f})")


if __name__ == "__main__":
    main()
