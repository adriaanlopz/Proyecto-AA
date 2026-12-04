# Experimentos de la entrega final

Intentos de mejora de las dos líneas que compiten (diciembre de 2026), después de que el profesor confirmara las métricas de la fase competitiva: **ROC-AUC** sobre la probabilidad en clasificación y **MAE** en regresión.

Usan las mismas particiones, semilla y preprocesado que los notebooks (`src/`), pero algunas librerías que el proyecto no necesita (CatBoost, LightGBM, XGBoost y Optuna). Por eso van aparte, con su propio archivo de dependencias, y la API no depende de ellas.

```bash
python -m venv .venv_exp
.venv_exp\Scripts\python -m pip install -r requirements.txt -r experimentos/requirements-experimentos.txt
cd experimentos
..\.venv_exp\Scripts\python regresion_mediana.py
```

La salida de cada script está en `resultados/`.

## Regla de decisión, fijada antes de ver los resultados

Un modelo nuevo sustituye al actual solo si gana en al menos el **80 % de las 25 particiones** de la validación cruzada repetida 5 × 5, la misma regla que la decisión #17. Después se evalúa una vez en test.

## Regresión: `dias_salud_fisica_mala` (MAE)

| Script | Qué prueba | MAE (CV) | Conclusión |
|---|---|---|---|
| `regresion_ajuste_dos_partes.py` | 60 combinaciones de hiperparámetros para las dos partes del modelo del PC2 | 3,685 (base 3,688) | Ajustar no arregla el problema de fondo |
| `regresion_mediana.py` | Mediana de toda la distribución: un clasificador por umbral, o uno multiclase | **3,458** / 3,472 | La idea funciona por dos caminos |
| `regresion_mediana_lightgbm_catboost.py` | LightGBM y CatBoost con pérdida absoluta directa, y la mediana con LightGBM | 3,479 a 3,606 | Ninguno mejora al boosting de sklearn |
| `regresion_combinaciones.py` | Media de las curvas de varios aprendices; nivel 0,45, 0,5 o 0,55 | 3,458 a 3,511 | Lo mejor es lo más sencillo: un aprendiz y nivel 0,5 |
| `regresion_5x5.py` | Finalista frente al modelo del PC2 en las 25 particiones | 3,482 frente a 3,697 | **Gana en 25 de 25** (−0,215 días): se adopta (decisión #28) |

## Clasificación: `diabetes` (ROC-AUC)

| Script | Qué prueba | ROC-AUC (CV) | Conclusión |
|---|---|---|---|
| `clasificacion_alternativas.py` | CatBoost, LightGBM y XGBoost, solos y en todas las combinaciones con la logística y el boosting actuales (25 particiones) | Mejor combinación: 0,8276 (actual 0,8275), gana en 16 de 25 | No alcanza la regla |
| `clasificacion_optuna.py` | Ajuste bayesiano (Optuna) de LightGBM (40 pruebas) y CatBoost (25) | 0,8276 los dos | Mismo techo |

**Decisión: se mantiene el ensamble del PC2** (decisión #29). Todos los modelos razonables se quedan en 0,826 a 0,828, el mismo rango que publican otros trabajos con estos datos (BRFSS). El límite está en la información de la encuesta, no en el algoritmo.
