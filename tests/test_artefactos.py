"""El modelo que sirve la API tiene que ser el mismo que se validó en los notebooks."""

from pathlib import Path

import joblib
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

RAIZ = Path(__file__).resolve().parents[1]
BOOSTING = (HistGradientBoostingClassifier, HistGradientBoostingRegressor)


def buscar_boostings(objeto, vistos: set | None = None) -> list:
    """Todos los gradient boosting que hay dentro de un modelo, estén a la profundidad que estén."""
    vistos = set() if vistos is None else vistos
    if id(objeto) in vistos:
        return []
    vistos.add(id(objeto))
    if isinstance(objeto, BOOSTING):
        return [objeto]
    # 1. Se baja por listas, tuplas y diccionarios (pasos de un Pipeline, modelos de un ensamble...)
    if isinstance(objeto, (list, tuple)):
        hijos = list(objeto)
    elif isinstance(objeto, dict):
        hijos = list(objeto.values())
    # 2. Y por los atributos de cualquier estimador de sklearn o propio (DistribucionDias)
    elif hasattr(objeto, "get_params"):
        hijos = list(vars(objeto).values())
    else:
        hijos = []
    return [b for hijo in hijos for b in buscar_boostings(hijo, vistos)]


@pytest.mark.parametrize("linea", ["clasificacion", "regresion"])
def test_boosting_sin_parada_temprana(linea: str) -> None:
    """Con más de 10 000 filas sklearn activa sola la parada temprana, y solo pasaría en el modelo final
    (los pliegues de la validación cruzada tienen menos filas). El número de árboles lo decidiría la
    log-loss sobre un 10 % apartado, no la validación cruzada: el modelo servido no sería el validado."""
    ruta = RAIZ / "artifacts" / f"proy_modelo_{linea}.joblib"
    if not ruta.is_file():
        pytest.skip(f"Falta el artefacto: ejecutar antes `python src/entrenar.py {linea}`")
    boostings = buscar_boostings(joblib.load(ruta))
    assert boostings, "No se ha encontrado ningún gradient boosting dentro del modelo"
    for b in boostings:
        assert b.early_stopping is False
        if hasattr(b, "n_iter_"):  # los ya entrenados hacen todas las iteraciones fijadas
            assert b.n_iter_ == b.max_iter
