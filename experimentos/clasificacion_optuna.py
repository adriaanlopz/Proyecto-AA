import pickle

import numpy as np
import optuna
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from comun import datos, md, pp

optuna.logging.set_verbosity(optuna.logging.WARNING)
X, _, y, _ = datos("clasificacion")
SPLITS = list(md.validacion_cruzada().split(X, y))
pre = pp.construir_preprocesador("clasificacion")
CACHE = []
for tr, va in SPLITS:
    p = clone(pre).fit(X.iloc[tr], y.iloc[tr])
    CACHE.append((p.transform(X.iloc[tr]), y.iloc[tr], p.transform(X.iloc[va]), y.iloc[va]))


def auc(modelo):
    return np.mean([roc_auc_score(yv, clone(modelo).fit(Xt, yt).predict_proba(Xv)[:, 1]) for Xt, yt, Xv, yv in CACHE])


def lgbm(t):
    return LGBMClassifier(
        n_estimators=t.suggest_int("n_estimators", 200, 1500), learning_rate=t.suggest_float("learning_rate", 0.005, 0.1, log=True),
        num_leaves=t.suggest_int("num_leaves", 3, 31), min_child_samples=t.suggest_int("min_child_samples", 20, 300),
        subsample=t.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
        colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 50, log=True), random_state=pp.SEMILLA, verbose=-1, n_jobs=8)


def cat(t):
    return CatBoostClassifier(
        iterations=t.suggest_int("iterations", 200, 1500), learning_rate=t.suggest_float("learning_rate", 0.005, 0.1, log=True),
        depth=t.suggest_int("depth", 2, 6), l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 50, log=True),
        random_strength=t.suggest_float("random_strength", 0.1, 5, log=True),
        random_seed=pp.SEMILLA, verbose=0, thread_count=8, allow_writing_files=False)


res = {}
for nombre, f, n in (("lgbm", lgbm, 40), ("cat", cat, 25)):
    est = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=pp.SEMILLA))
    est.optimize(lambda t, f=f: auc(f(t)), n_trials=n)
    res[nombre] = (est.best_value, est.best_params)
    print(nombre, round(est.best_value, 4), est.best_params, flush=True)
pickle.dump(res, open("optuna_clasif.pkl", "wb"))
