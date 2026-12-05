import itertools
import pickle
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from comun import datos, md, pp

X, _, y, _ = datos("clasificacion")
SPLITS = list(md.validacion_cruzada(5).split(X, y))
cfg = md.CONFIG_FINAL["clasificacion"]

candidatos = {
    "actual": md.construir_final("clasificacion"),
    "logistica": md.construir_modelo("clasificacion", md.logistica_splines(**cfg["params_logistica"])),
    "hgb": md.construir_modelo("clasificacion", md.gradient_boosting(**cfg["params_boosting"])),
    "catboost": md.construir_modelo("clasificacion", CatBoostClassifier(
        iterations=1000, learning_rate=0.03, depth=6, l2_leaf_reg=5, random_seed=pp.SEMILLA,
        verbose=0, thread_count=8, allow_writing_files=False)),
    "lightgbm": md.construir_modelo("clasificacion", LGBMClassifier(
        n_estimators=600, learning_rate=0.02, num_leaves=15, min_child_samples=50, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, random_state=pp.SEMILLA, verbose=-1, n_jobs=8)),
    "xgboost": md.construir_modelo("clasificacion", XGBClassifier(
        n_estimators=600, learning_rate=0.02, max_depth=4, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, reg_lambda=5, random_state=pp.SEMILLA, n_jobs=8, eval_metric="logloss")),
}

oof = {n: [] for n in candidatos}
for i, (tr, va) in enumerate(SPLITS):
    for n, m in candidatos.items():
        t = time.perf_counter()
        p = clone(m).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
        oof[n].append(p)
    print("pliegue", i, {n: round(roc_auc_score(y.iloc[va], oof[n][-1]), 4) for n in oof}, flush=True)

pickle.dump({"oof": oof, "splits": SPLITS, "y": y.values}, open(sys.argv[1], "wb"))


def auc_por_pliegue(probs):
    return np.array([roc_auc_score(y.iloc[va], p) for (tr, va), p in zip(SPLITS, probs, strict=True)])


base = auc_por_pliegue(oof["actual"])
filas = []
nombres = [n for n in oof if n != "actual"]
for r in range(1, 5):
    for combo in itertools.combinations(nombres, r):
        probs = [np.mean([oof[n][i] for n in combo], axis=0) for i in range(len(SPLITS))]
        a = auc_por_pliegue(probs)
        filas.append({"modelo": " + ".join(combo), "AUC": a.mean(), "dif": (a - base).mean(),
                      "gana": int((a > base).sum()), "de": len(SPLITS)})
res = pd.DataFrame(filas).sort_values("AUC", ascending=False)
print("actual", round(base.mean(), 4))
print(res.head(20).round(4).to_string(index=False))
