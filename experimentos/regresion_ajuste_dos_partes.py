import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.model_selection import ParameterSampler

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = Path(sys.argv[1])
sys.path.insert(0, str(RAIZ / "src"))
import modelado as md
import preprocesamiento as pp

warnings.filterwarnings("ignore")
LINEA = "regresion"
crudo = pp.cargar_datos(RAIZ / "proy_diabetes_dev.csv")
X_train_todo, X_test_todo, y_train, y_test = pp.dividir(crudo, LINEA)
COLUMNAS = pp.columnas_crudas(LINEA)
X_train = X_train_todo[COLUMNAS]
PLIEGUES = md.validacion_cruzada_regresion(y_train)

espacio_clf = {
    "learning_rate": loguniform(0.01, 0.2),
    "max_iter": randint(100, 800),
    "max_leaf_nodes": randint(4, 32),
    "min_samples_leaf": randint(20, 200),
    "l2_regularization": loguniform(1e-3, 10),
}


def limpiar_params(p):
    return {k: round(float(v), 4) if isinstance(v, float) else int(v) for k, v in p.items()}


def evaluar(pc, pr):
    modelo = md.construir_regresion(md.dos_partes(0.5, pc, pr))
    r = md.evaluar_cv_regresion(modelo, X_train, y_train, PLIEGUES)
    return r[["MAE", "RMSE", "R²", "Media predicha"]].mean().to_dict()


filas = []
inicio = time.time()
base = evaluar({}, {})
filas.append({"fase": "base", "clf": {}, "reg": {}} | base)
print("base", base, flush=True)

for i, p in enumerate(ParameterSampler(espacio_clf, n_iter=30, random_state=pp.SEMILLA)):
    pc = limpiar_params(p)
    m = evaluar(pc, {})
    filas.append({"fase": "clasificador", "clf": pc, "reg": {}} | m)
    print("clf", i, round(m["MAE"], 4), pc, flush=True)

mejor_clf = min((f for f in filas if f["fase"] in ("base", "clasificador")), key=lambda f: f["MAE"])["clf"]

for i, p in enumerate(ParameterSampler(espacio_clf, n_iter=30, random_state=pp.SEMILLA + 1)):
    pr = limpiar_params(p)
    m = evaluar(mejor_clf, pr)
    filas.append({"fase": "regresor", "clf": mejor_clf, "reg": pr} | m)
    print("reg", i, round(m["MAE"], 4), pr, flush=True)

res = pd.DataFrame(filas).sort_values("MAE")
SALIDA.write_text(res.to_json(orient="records", force_ascii=False, indent=1), encoding="utf-8")
print("minutos", round((time.time() - inicio) / 60, 1))
print(res.head(10)[["fase", "MAE", "RMSE", "R²", "Media predicha", "clf", "reg"]].to_string())
