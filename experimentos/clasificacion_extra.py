"""Pruebas extra de clasificación que no están en el notebook 03 (ninguna mejora el ensamble en más de 0,001).

Uso, desde la raíz del repositorio (unos 3 minutos con 4 núcleos):

    python experimentos/clasificacion_extra.py

Usa la misma partición de train y las mismas 25 particiones (CV 5 × 5) que el notebook 03.
Para cada modelo guarda la probabilidad fuera de pliegue y compara su ROC-AUC con el del
ensamble final, partición a partición. El resultado se guarda en
`reports/clasificacion_extra.csv`.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import modelado as md  # noqa: E402
import preprocesamiento as pp  # noqa: E402

warnings.filterwarnings("ignore")
LINEA = "clasificacion"
CFG = md.CONFIG_FINAL[LINEA]
PB = CFG["params_boosting"]

# Sentido esperado de cada variable (+1 sube el riesgo, -1 lo baja); las demás, sin restricción
MONOTONIA = {
    "imc": 1, "salud_general": 1, "nivel_educativo": -1, "nivel_ingresos": -1, "presion_alta": 1,
    "colesterol_alto": 1, "chequeo_colesterol_5a": 1, "ictus": 1, "enfermedad_cardiaca": 1,
    "actividad_fisica": -1, "dificultad_caminar": 1, "imc_categoria": 1, "n_factores_riesgo_cv": 1,
}


def modelos() -> dict:
    """Miembros del ensamble final y modelos alternativos, todos con datos crudos de entrada."""
    interacciones = make_pipeline(
        FunctionTransformer(md.quitar_derivadas),
        PolynomialFeatures(2, interaction_only=True, include_bias=False),
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=5000),
    )
    return {
        "logística + splines": md.construir_modelo(LINEA, md.logistica_splines(**CFG["params_logistica"])),
        "boosting": md.construir_modelo(LINEA, md.gradient_boosting(**PB)),
        "boosting, nulos nativos": md.construir_modelo(LINEA, md.gradient_boosting(**PB), imputar=False),
        "boosting monótono": md.construir_modelo(LINEA, md.gradient_boosting(**PB, monotonic_cst=MONOTONIA)),
        "random forest": md.construir_modelo(LINEA, RandomForestClassifier(
            n_estimators=500, min_samples_leaf=20, max_features=0.33, random_state=pp.SEMILLA)),
        "extra trees": md.construir_modelo(LINEA, ExtraTreesClassifier(
            n_estimators=500, min_samples_leaf=15, max_features=0.5, random_state=pp.SEMILLA)),
        "red neuronal (32)": md.construir_modelo(LINEA, MLPClassifier(
            hidden_layer_sizes=(32,), alpha=0.1, early_stopping=True, max_iter=500, random_state=pp.SEMILLA)),
        "logística con interacciones": md.construir_modelo(LINEA, interacciones),
    }


def probabilidad(nombre, modelo, X, y, entreno, valida):
    ajustado = clone(modelo).fit(X.iloc[entreno], y.iloc[entreno])
    return nombre, valida, ajustado.predict_proba(X.iloc[valida])[:, 1]


def main() -> None:
    crudo = pp.cargar_datos()
    X_train, _, y_train, _ = pp.dividir(crudo, LINEA)
    X_train = X_train[pp.columnas_crudas(LINEA)]
    pliegues = list(md.validacion_cruzada(repeticiones=5).split(X_train, y_train))
    catalogo = modelos()
    tareas = [(n, m, e, v) for n, m in catalogo.items() for e, v in pliegues]
    salida = Parallel(n_jobs=-1)(delayed(probabilidad)(n, m, X_train, y_train, e, v) for n, m, e, v in tareas)

    # Probabilidades fuera de pliegue por partición: {modelo: probabilidades}
    por_particion = [dict() for _ in pliegues]
    for k, (nombre, valida, proba) in enumerate(salida):
        por_particion[k % len(pliegues)][nombre] = proba

    filas = []
    for (entreno, valida), p in zip(pliegues, por_particion):
        y = y_train.iloc[valida]
        ensamble = (p["logística + splines"] + p["boosting"]) / 2
        candidatos = {"ensamble final (logística + boosting)": ensamble} | p
        for w in (0.3, 0.7):
            candidatos[f"ensamble con peso {w} en la logística"] = w * p["logística + splines"] + (1 - w) * p["boosting"]
        for tercero in ("random forest", "extra trees", "red neuronal (32)", "logística con interacciones"):
            candidatos[f"ensamble + {tercero}"] = (p["logística + splines"] + p["boosting"] + p[tercero]) / 3
        filas.append({n: roc_auc_score(y, v) for n, v in candidatos.items()})

    auc = pd.DataFrame(filas)
    base = auc["ensamble final (logística + boosting)"]
    tabla = pd.DataFrame({
        "ROC-AUC": auc.mean(),
        "diferencia con el ensamble": auc.sub(base, axis=0).mean(),
        "particiones en que mejora (de 25)": auc.gt(base, axis=0).sum(),
    }).sort_values("ROC-AUC", ascending=False)
    ruta = pp.RUTA_PROYECTO / "reports" / "clasificacion_extra.csv"
    tabla.round(4).to_csv(ruta)
    print(tabla.round(4).to_string())
    print(f"Guardado {ruta.relative_to(pp.RUTA_PROYECTO)}")


if __name__ == "__main__":
    main()
