import json
import sys

import pandas as pd

from comun import MedianaMulticlase, MedianaPorUmbrales, cv_regresion, datos, md, pp

X, _, y, _ = datos("regresion")
PLIEGUES = md.validacion_cruzada_regresion(y)
candidatos = {
    "Dos partes (actual)": md.dos_partes(0.5),
    "Mediana por umbrales (boosting)": MedianaPorUmbrales(md.gradient_boosting()),
    "Mediana multiclase (boosting)": MedianaMulticlase(md.gradient_boosting(max_iter=200)),
}
filas = {}
for nombre, est in candidatos.items():
    r, seg = cv_regresion(est, X, y, PLIEGUES)
    filas[nombre] = r.mean().to_dict() | {"segundos": seg}
    print(nombre, round(filas[nombre]["MAE"], 4), "por pliegue:", [round(v, 3) for v in r["MAE"]], f"{seg:.0f}s", flush=True)
print(pd.DataFrame(filas).T[["MAE", "RMSE", "R²", "MAE (0 días)", "MAE (1-29 días)", "MAE (30 días)", "Media predicha", "segundos"]].round(3).to_string())
