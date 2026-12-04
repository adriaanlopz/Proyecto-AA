import pickle
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone

from comun import MedianaPorUmbrales, datos, md, pp

X, _, y, _ = datos("regresion")
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
PLIEGUES = md.validacion_cruzada_regresion(y, repeticiones=REPS)
pre = pp.construir_preprocesador("regresion")

aprendices = {
    "hgb": md.gradient_boosting(),
    "lgbm": LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, random_state=pp.SEMILLA,
                           verbose=-1, n_jobs=8),
    "cat": CatBoostClassifier(iterations=300, learning_rate=0.08, depth=5, random_seed=pp.SEMILLA, verbose=0,
                              thread_count=8, allow_writing_files=False),
}
if len(sys.argv) > 3:
    aprendices = {k: v for k, v in aprendices.items() if k in sys.argv[3].split(",")}

probs = {n: [] for n in aprendices}
for i, (tr, va) in enumerate(PLIEGUES):
    p = clone(pre).fit(X.iloc[tr], y.iloc[tr])
    Xtr, Xva = p.transform(X.iloc[tr]), p.transform(X.iloc[va])
    for n, a in aprendices.items():
        t = time.perf_counter()
        m = MedianaPorUmbrales(a).fit(Xtr, y.iloc[tr])
        probs[n].append((m.umbrales_, m.prob_supera(Xva)))
        print("pliegue", i, n, f"{time.perf_counter() - t:.0f}s", flush=True)

pickle.dump({"probs": probs, "pliegues": PLIEGUES, "y": y.values}, open(sys.argv[1], "wb"))


def mediana(umbrales, P, nivel=0.5):
    k = (np.minimum.accumulate(P, axis=1) > 1 - nivel).sum(axis=1)
    return np.asarray(list(umbrales) + [30], dtype=float)[k]


def mae_cv(fn):
    return np.array([np.abs(y.iloc[va].values - fn(i)).mean() for i, (tr, va) in enumerate(PLIEGUES)])


filas = []
nombres = list(aprendices)
combos = [[n] for n in nombres] + [list(c) for r in (2, 3) for c in __import__("itertools").combinations(nombres, r)]
for combo in combos:
    for nivel in (0.45, 0.5, 0.55):
        def fn(i, combo=combo, nivel=nivel):
            u = probs[combo[0]][i][0]
            return mediana(u, np.mean([probs[n][i][1] for n in combo], axis=0), nivel)
        a = mae_cv(fn)
        filas.append({"modelo": "+".join(combo), "nivel": nivel, "MAE": a.mean(), "por_pliegue": np.round(a, 3).tolist()})
print(pd.DataFrame(filas).sort_values("MAE").to_string(index=False))
