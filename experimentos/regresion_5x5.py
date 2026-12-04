import json

import numpy as np

from comun import MedianaPorUmbrales, cv_regresion, datos, md

X, X_test, y, y_test = datos("regresion")
PLIEGUES = md.validacion_cruzada_regresion(y, repeticiones=5)
r_act, _ = cv_regresion(md.dos_partes(0.5), X, y, PLIEGUES)
print("actual", r_act["MAE"].mean(), flush=True)
r_new, _ = cv_regresion(MedianaPorUmbrales(md.gradient_boosting()), X, y, PLIEGUES)
d = r_new["MAE"].values - r_act["MAE"].values
res = {
    "cv_actual": r_act.mean().to_dict(), "cv_nuevo": r_new.mean().to_dict(),
    "dif_media": float(d.mean()), "gana": int((d < 0).sum()), "de": len(d),
}
print(json.dumps(res, indent=1, ensure_ascii=False), flush=True)
json.dump(res, open("final_regr_cv.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
