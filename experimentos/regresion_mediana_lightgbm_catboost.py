import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

from comun import MedianaMulticlase, MedianaPorUmbrales, cv_regresion, datos, md, pp

X, _, y, _ = datos("regresion")
PLIEGUES = md.validacion_cruzada_regresion(y)


def lgbm_clf(**p):
    base = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, random_state=pp.SEMILLA, verbose=-1, n_jobs=8)
    return LGBMClassifier(**(base | p))


candidatos = {
    "LightGBM L1 directo": LGBMRegressor(objective="l1", n_estimators=800, learning_rate=0.03, num_leaves=15,
                                         min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                         random_state=pp.SEMILLA, verbose=-1, n_jobs=8),
    "CatBoost MAE directo": CatBoostRegressor(loss_function="MAE", iterations=1500, learning_rate=0.05, depth=6,
                                              random_seed=pp.SEMILLA, verbose=0, thread_count=8,
                                              allow_writing_files=False),
    "Mediana por umbrales (LightGBM)": MedianaPorUmbrales(lgbm_clf()),
    "Mediana multiclase (LightGBM)": MedianaMulticlase(lgbm_clf(n_estimators=250)),
    "Mediana multiclase (CatBoost)": MedianaMulticlase(CatBoostClassifier(
        loss_function="MultiClass", iterations=800, learning_rate=0.05, depth=5, random_seed=pp.SEMILLA,
        verbose=0, thread_count=8, allow_writing_files=False)),
}
filas = {}
for nombre, est in candidatos.items():
    r, seg = cv_regresion(est, X, y, PLIEGUES)
    filas[nombre] = r.mean().to_dict() | {"segundos": seg}
    print(nombre, round(filas[nombre]["MAE"], 4), "por pliegue:", [round(v, 3) for v in r["MAE"]], f"{seg:.0f}s", flush=True)
print(pd.DataFrame(filas).T[["MAE", "RMSE", "R²", "MAE (0 días)", "MAE (1-29 días)", "MAE (30 días)", "Media predicha", "segundos"]].round(3).to_string())
