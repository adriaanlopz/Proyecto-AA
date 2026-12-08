# Experimentos de la entrega final

Intentos de mejora de las dos líneas que compiten (diciembre de 2026), después de que el profesor confirmara las métricas de la fase competitiva: **ROC-AUC** sobre la probabilidad en clasificación y **MAE** en regresión.

Usan las mismas particiones, semilla y preprocesado que los notebooks (`src/`). Los de CatBoost, LightGBM, XGBoost y Optuna necesitan además algunas librerías que el proyecto no usa (CatBoost, LightGBM, XGBoost y Optuna); por eso van aparte, con su propio archivo de dependencias, y la API no depende de ellas. `clasificacion_extra.py` y `regresion_cara_a_cara.py` solo usan las librerías del proyecto y se lanzan desde la raíz (ver el README principal).

```bash
python -m venv .venv_exp
.venv_exp\Scripts\python -m pip install -r requirements.txt -r experimentos/requirements-experimentos.txt
cd experimentos
..\.venv_exp\Scripts\python regresion_mediana.py
```

La salida de cada script está en `resultados/` (la de `clasificacion_extra.py`, en `reports/clasificacion_extra.csv`). Los scripts con CatBoost, LightGBM, XGBoost y Optuna se lanzaron el 5 de diciembre, antes de anular los 29 IMC por encima de 70 (decisión #28 del README principal). No se han vuelto a lanzar con los datos limpios; el cara a cara del final sí está hecho con ellos.

## Regla de decisión, fijada antes de ver los resultados

Un modelo nuevo sustituye al actual solo si gana en al menos el **80 % de las 25 particiones** de la validación cruzada repetida 5 × 5, la misma regla que la decisión #17. Después se evalúa una vez en test.

## Regresión: `dias_salud_fisica_mala` (MAE)

| Script | Qué prueba | MAE (CV) | Conclusión |
|---|---|---|---|
| `regresion_ajuste_dos_partes.py` | 60 combinaciones de hiperparámetros para las dos partes del modelo del PC2 | 3,685 (base 3,688) | Ajustar no arregla el problema de fondo |
| `regresion_mediana.py` | Mediana de toda la distribución: un clasificador por umbral, o uno multiclase | **3,458** / 3,472 | La idea funciona por dos caminos |
| `regresion_mediana_lightgbm_catboost.py` | LightGBM y CatBoost con pérdida absoluta directa, y la mediana con LightGBM | 3,479 a 3,606 | Ninguno mejora al boosting de sklearn |
| `regresion_combinaciones.py` | Media de las curvas de varios aprendices; nivel 0,45, 0,5 o 0,55 | 3,458 a 3,511 | Lo mejor es lo más sencillo: un aprendiz y nivel 0,5 |
| `regresion_5x5.py` | Finalista frente al modelo del PC2 en las 25 particiones | 3,482 frente a 3,697 | **Gana en 25 de 25** (−0,215 días): pasó a ser la referencia que debía superar la distribución de los días |
| `regresion_cara_a_cara.py` | Esa mediana por umbrales frente a la distribución de los días (modelo final), con los datos limpios y las mismas 25 particiones | 3,480 frente a **3,439** | **La distribución de los días gana en 24 de 25** (−0,041 días): se mantiene (decisión #38) |

Las dos propuestas parten de la misma idea: el MAE se minimiza con la mediana, así que hay que estimar la distribución de los días de cada paciente y quedarse con su mediana. La mediana por umbrales usa un boosting para cada día, del 0 al 29. La distribución de los días usa clasificadores solo en los días donde se amontonan las respuestas (0, 1, 2, 3, 4, 5, 7, 10, 14, 15, 20, 25 y 29) y promedia esa curva con la de un modelo de dos partes: un clasificador para saber si el paciente tiene algún día y 16 cuantiles para saber cuántos.

## Clasificación: `diabetes` (ROC-AUC)

| Script | Qué prueba | ROC-AUC (CV) | Conclusión |
|---|---|---|---|
| `clasificacion_alternativas.py` | CatBoost, LightGBM y XGBoost, solos y en todas las combinaciones con la logística y el boosting actuales (25 particiones) | Mejor combinación: 0,8276 (actual 0,8275), gana en 16 de 25 | No alcanza la regla |
| `clasificacion_optuna.py` | Ajuste bayesiano (Optuna) de LightGBM (40 pruebas) y CatBoost (25) | 0,8276 los dos | Mismo techo |
| `clasificacion_extra.py` | Extremadamente aleatorios, red neuronal, logística con interacciones, boosting monótono o con nulos nativos, otros pesos y un tercer modelo (25 particiones, datos limpios) | Mejor: el ensamble más una logística con interacciones, 0,8284 (actual 0,8276), gana en 22 de 25 | Sube menos de 0,001 a cambio de 210 columnas más (decisión #32) |

**Decisión: se mantiene el ensamble del PC2** (decisiones #17 y #32). Todos los modelos razonables se quedan en 0,826 a 0,828, el mismo rango que publican otros trabajos con estos datos (BRFSS). El límite está en la información de la encuesta, no en el algoritmo.
