# Proyecto de Aprendizaje Automático: encuesta de salud y diabetes

Proyecto de la asignatura de Aprendizaje Automático (UIE). A partir de la encuesta anual de salud de un consorcio de atención primaria (`proy_diabetes_dev.csv`) se abordan tres líneas de trabajo:

| Línea | Tarea | Objetivo | Estado |
|---|---|---|---|
| Clusterización | Perfiles de paciente interpretables | — | **Modelada y servida en la API** |
| Clasificación | Cribado de diabetes | `diabetes` (sí/no) | **Modelada y servida en la API** |
| Regresión | Carga de enfermedad | `dias_salud_fisica_mala` (0–30) | **Modelada y servida en la API** |

## Resultados en una tabla

| Línea | Modelo final | Métrica | Validación cruzada 5 × 5 | Test | Referencia (Dummy) |
|---|---|---|---|---|---|
| Clasificación | Ensamble: logística con *splines* + *gradient boosting*, umbral 0,34 | ROC-AUC | 0,828 | **0,826** | 0,500 |
| Regresión | Distribución de los días y su mediana (*gradient boosting*) | MAE (días) | 3,44 | **3,49** | 5,00 |
| Clusterización | K-means, 5 perfiles | Estabilidad entre mitades (ARI) | **0,96** | — | — |

Validación y test dan prácticamente lo mismo: los modelos **no están sobreajustados**. Cada modelo se eligió solo con validación cruzada y solo sustituye a otro si gana en al menos 20 de las 25 particiones. El test se usó al final para confirmarlo. Las métricas de clasificación y regresión son las de la fase competitiva (ROC-AUC sobre la probabilidad y MAE).

## Estado

**Punto de control 1 (S09)**
- [x] Análisis exploratorio completo → `notebooks/01_eda.ipynb`
- [x] Código de preprocesado → `src/preprocesamiento.py`
- [x] Versión preprocesada de los datos → `data/processed/` y `models/preprocesadores/`

**Punto de control 2 (S12)**
- [x] Revisión pedida en el PC1: objetivos cruzados como predictores → descartados con evidencia (decisión #13)
- [x] Clasificación modelada → `notebooks/03_modelado_clasificacion.ipynb` y `src/modelado.py`
- [x] Artefacto final reproducible → `python src/entrenar.py clasificacion` → `artifacts/`
- [x] API común respondiendo para las tres líneas → `src/servicio.py`, con 33 pruebas en `tests/`
- [x] ZIP de entrega con `data/processed/` y artefactos → `python src/empaquetar.py`
- [x] Regresión modelada y servida → `notebooks/04_modelado_regresion.ipynb` y `python src/entrenar.py regresion`
- [x] Clusterización modelada y servida → `notebooks/05_clusterizacion.ipynb` y `python src/entrenar.py clusterizacion`

**Entrega final (S15)**
- [x] Calidad de datos: los 29 IMC por encima de 70 se tratan como error de registro (EDA, sección 2.4; decisión #28)
- [x] Las cifras de calidad de datos se comprueban solas al final del EDA (sección 11, 14 `assert`; decisión #37)
- [x] Clasificación revisada con los datos limpios y defensa del umbral de cribado fuera de la muestra (notebook 03, sección 7.3)
- [x] Regresión: nuevo modelo que estima la distribución de los días y devuelve su mediana (notebook 04, secciones 5 y 6)
- [x] Pruebas extra que no entran en los notebooks (CatBoost, LightGBM, XGBoost, Optuna y otras familias) → `experimentos/`
- [x] ZIP de código y ZIP de pesos → `python src/empaquetar.py` (ver «Cómo reproducir»), sin el CSV original porque tiene datos personales (decisión #36). El informe y las transparencias se entregan aparte, en PDF

## Resultados: clasificación (`diabetes`)

Modelo: **ensamble por voto suave** de una regresión logística con *splines* y un *gradient boosting* poco profundo. Umbral de decisión: **0,34**. En la fase competitiva esta línea se mide con el ROC-AUC de la `probabilidad`, la misma métrica con la que se ha elegido el modelo.

| | CV en train¹ | Test (n = 2 550) · IC 95 % | Dummy |
|---|---|---|---|
| ROC-AUC | 0,828 | **0,826** [0,809–0,842] | 0,500 |
| PR-AUC | 0,681 | 0,683 [0,647–0,717] | 0,333 |
| Brier | 0,157 | 0,158 [0,150–0,166] | 0,222 |
| Sensibilidad (umbral 0,34) | 0,783 | **0,765** [0,735–0,795] | 0 |
| Especificidad (umbral 0,34) | 0,720 | 0,717 [0,696–0,737] | 1 |

¹ ROC-AUC, PR-AUC y Brier: media de la CV repetida 5 × 5. Sensibilidad y especificidad: predicciones fuera de pliegue de la CV de 5 pliegues, con las que se eligió el umbral.

Detecta 649 de los 848 diabéticos de test. Uno de cada 1,7 pacientes citados es diabético, frente a uno de cada 3 si se citara al azar. Las variables más influyentes son salud percibida, IMC, edad, hipertensión y colesterol. Detalle completo y figuras 21–28 en el notebook 03.

**Por qué 0,34.** El máximo F1 y Youden coinciden en 0,34. Youden no depende de la prevalencia, así que el criterio vale fuera de esta muestra remuestreada, y con probabilidades bien calibradas cae donde la probabilidad iguala a la prevalencia: se cita a quien tiene más riesgo que el paciente medio. Equivale a considerar un falso negativo 1,9 veces peor que un falso positivo. Con una prevalencia real del 10–15 % el mismo corte cita a los mismos pacientes con la misma sensibilidad, pero el VPP baja a 0,24–0,33 (notebook 03, sección 7.3).

## Resultados: regresión (`dias_salud_fisica_mala`)

Modelo: **distribución de los días de cada paciente**, que devuelve su **mediana**. Estima P(días ≤ k) de dos formas y las promedia: un clasificador de P(días > 0) con 16 regresores de cuantiles de los días positivos, y 13 clasificadores, uno por cada corte donde se amontonan las respuestas (0, 1, 2, 3, 4, 5, 7, 10, 14, 15, 20, 25 y 29). La predicción es el primer k con P(días ≤ k) ≥ 0,5. Todo con *gradient boosting*; los nulos se dejan al boosting. En la fase competitiva esta línea se mide con el MAE.

| | CV repetida 5 × 5 | Test (n = 2 550) · IC 95 % | Dummy mediana (0) | Dummy media |
|---|---|---|---|---|
| MAE (días) | 3,44 | **3,49** [3,22–3,75] | 5,00 | 6,86 |
| RMSE (días) | 7,59 | 7,75 [7,30–8,17] | 10,69 | 9,45 |
| R² | 0,35 | 0,33 [0,26–0,40] | −0,28 | 0,00 |

Mejora un 30 % el MAE de la mejor referencia. En las mismas 25 particiones gana en 24 al modelo de dos partes con su mejor umbral (MAE 3,54) y en las 25 al boosting de Poisson (4,26); los tres se ajustaron con el MAE. Las variables que más pesan son la salud percibida, los días de mala salud mental y la dificultad para caminar. Detalle completo y figuras 29–31 en el notebook 04.

**Por qué la mediana y no la media.** El MAE se minimiza con la mediana de cada paciente, no con la media (pérdida cuadrática), y con un 60 % de ceros la diferencia es grande: los modelos de la media se quedan en un MAE de 4,26. Para planificar la demanda hacen falta totales, y los totales salen de la media: el mismo modelo da la **media esperada** de cada paciente (`DistribucionDias.media`), que en test es de 5,03 días frente a 5,00 reales. La suma de lo que devuelve la API (medianas) no sirve para eso.

## Resultados: clusterización (perfiles de paciente)

Modelo: **K-means con 5 grupos** sobre 10 variables de salud y hábitos, imputadas y estandarizadas. Los objetivos y las sociodemográficas no se usan para formar los grupos, solo para describirlos. Estabilidad entre mitades de los datos: ARI = 0,96.

| Grupo | Pacientes | Perfil en una frase | Diabetes¹ | Días salud física¹ |
|---|---|---|---|---|
| 2 · Sanos y activos | 39 % | Los más jóvenes, sin hipertensión, activos y con buena salud percibida | 10 % | 1,5 |
| 1 · Hipertensos sin síntomas | 30 % | Mayores con hipertensión y colesterol, pero que se encuentran bien | 39 % | 2,8 |
| 4 · Cardiópatas | 11 % | Los de más edad, todos con cardiopatía; más hombres | 60 % | 8,3 |
| 3 · Movilidad reducida y obesidad | 12 % | Todos con dificultad para caminar, IMC medio 32,2 y salud regular o mala | 55 % | 11,1 |
| 0 · Malestar psicológico | 8 % | 27 días al mes de mala salud mental y la peor salud percibida | 51 % | 16,3 |

¹ No se usaron para formar los grupos: que los separen tanto valida que los perfiles tienen sentido clínico. Detalle completo y figuras 32–34 en el notebook 05.

## Estructura

```
Proyecto/
├── proy_diabetes_dev.csv           datos crudos (no se modifican; no van en los ZIP, hay que copiarlos aquí)
├── requirements.txt
├── src/
│   ├── preprocesamiento.py         limpieza, variables derivadas, pipelines y particiones
│   ├── modelado.py                 catálogo de modelos, evaluación (CV, IC bootstrap) y CONFIG_FINAL
│   ├── entrenar.py                 reentrena la configuración final y guarda el artefacto de la API
│   ├── servicio.py                 API común (plantilla del profesor, sin modificar)
│   ├── empaquetar.py               genera los ZIP de código y de pesos y comprueba que no falte nada
│   └── eda_utils.py                estilo gráfico, estadísticos y gráficos
├── notebooks/
│   ├── 01_eda.ipynb                EDA (resumen ejecutivo, 11 secciones, figuras 01–20; la 11 comprueba las cifras)
│   ├── 02_preprocesado.ipynb       ejecución del preprocesado y comprobaciones
│   ├── 03_modelado_clasificacion.ipynb   selección, ajuste, umbral, test e interpretación (figuras 21–28)
│   ├── 04_modelado_regresion.ipynb       métrica, comparación, ajuste, test e interpretación (figuras 29–31)
│   └── 05_clusterizacion.ipynb           variables, algoritmo, número de grupos y perfiles (figuras 32–34)
├── data/processed/                 datos limpios y particiones transformadas (generado por el notebook 02)
├── models/preprocesadores/         preprocesadores ajustados solo con train (notebook 02)
├── artifacts/
│   ├── proy_modelo_clasificacion.joblib   modelo que carga la API (datos crudos → predicción)
│   ├── proy_modelo_clasificacion.json     metadatos: versión, columnas, configuración y métricas
│   ├── proy_modelo_regresion.joblib       modelo de regresión que carga la API
│   ├── proy_modelo_regresion.json         sus metadatos
│   ├── proy_modelo_clusterizacion.joblib  modelo de clusterización que carga la API
│   └── proy_modelo_clusterizacion.json    sus metadatos
├── reports/
│   ├── figures/                    figuras para informe y slides (PNG, 150 dpi)
│   ├── metricas_clasificacion.json métricas de CV y test (las genera el notebook 03)
│   ├── metricas_regresion.json     métricas de CV y test (las genera el notebook 04)
│   ├── metricas_clustering.json    métricas y perfiles de los grupos (los genera el notebook 05)
│   └── clasificacion_extra.csv     resultado de experimentos/clasificacion_extra.py
├── experimentos/
│   ├── README.md                   qué prueba cada script, regla de decisión y resultados
│   ├── clasificacion_extra.py      más modelos de clasificación probados con CV 5 × 5 (ninguno mejora el ensamble en más de 0,001)
│   ├── clasificacion_alternativas.py   CatBoost, LightGBM y XGBoost, solos y combinados con el ensamble
│   ├── clasificacion_optuna.py     LightGBM y CatBoost ajustados con Optuna
│   ├── regresion_*.py              alternativas de regresión y el cara a cara con el modelo final
│   ├── comun.py                    carga de datos y clases que comparten esos scripts
│   ├── requirements-experimentos.txt   librerías que solo necesitan los experimentos (la API no las usa)
│   └── resultados/                 salida de cada script
├── tests/                          pruebas del contrato de la API (las tres líneas)
└── ejemplos_api/peticion_<linea>.json     peticiones de demostración de las tres líneas (5 pacientes ficticios)
```

## Cómo reproducir

```bash
# 0. Copiar proy_diabetes_dev.csv en la raíz del proyecto (no va en los ZIP porque tiene datos personales)
pip install -r requirements.txt

# 1. Análisis, preprocesado y modelado (en este orden)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocesado.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_modelado_clasificacion.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/04_modelado_regresion.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/05_clusterizacion.ipynb

# 2. Artefacto final que sirve la API (reentrena con los 12 750 pacientes)
python src/entrenar.py clasificacion
python src/entrenar.py regresion
python src/entrenar.py clusterizacion

# 3. Pruebas del servicio
python -m pytest tests -q

# 4. (Opcional) experimentos que solo usan las librerías del proyecto, unos 3 minutos cada uno.
#    Los demás necesitan las suyas: ver experimentos/README.md
python experimentos/clasificacion_extra.py
python experimentos/regresion_cara_a_cara.py

# 5. ZIP de código (con data/processed y models) y ZIP de pesos, con la misma carpeta raíz
#    → entregas/equipo1_codigo.zip y entregas/equipo1_pesos.zip
python src/empaquetar.py
```

Todo usa una semilla fija (`SEMILLA = 42`), así que el resultado es reproducible. El notebook 01 termina con 14 comprobaciones (`assert`) de las cifras de calidad de datos y el 03 con 10 sobre el modelo que se va a servir. Los notebooks 03 y 04 verifican además que `modelado.CONFIG_FINAL` coincide con lo que han decidido, para que notebook y artefacto no se desincronicen.

## API

El servicio implementa el contrato común con la plantilla del profesor, sin cambios. Carga los artefactos de `artifacts/` y sirve las líneas cuyo artefacto existe; ahora mismo, las tres.

```bash
uvicorn src.servicio:app --host 0.0.0.0 --port 8000
```

| Método | Ruta | Qué hace | Respuesta correcta | Errores |
|---|---|---|---|---|
| `GET` | `/health` | Dice si el servicio está vivo y qué líneas sirve | `200` · `{"estado": "ok", "lineas": ["clasificacion", "clusterizacion", "regresion"], "modelo_version": "1.0.0"}` | |
| `POST` | `/predict` | Una predicción por instancia de la línea pedida | `200` · `{"linea", "modelo_version", "predicciones": [...]}`: `{"clase": 0/1, "probabilidad": p}` en clasificación, los días estimados (0 a 30) en regresión y el número de grupo (0 a 4) en clusterización | `422` si la línea no está servida, si el cuerpo no cumple el esquema o si una columna que usa el modelo no aparece en ninguna instancia |
| `GET` | `/docs` | Documentación interactiva (Swagger) para probarla desde el navegador | `200` | |

Demostración con la petición de ejemplo:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data-binary @ejemplos_api/peticion_clasificacion.json
```

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/predict -Method Post -ContentType "application/json; charset=utf-8" -InFile ejemplos_api/peticion_clasificacion.json
```

Cambiando `clasificacion` por `regresion` o `clusterizacion` en el nombre del fichero se prueban las otras dos líneas. Los pacientes son ficticios: traen columnas personales inventadas, codificaciones mezcladas y valores ausentes, para enseñar que el servicio los tolera.

**Qué acepta.** Instancias **crudas**, tal y como vienen en el CSV:
- Las columnas sobrantes se ignoran: PII, id, `usuario_alta_datos` y los objetivos.
- Valores en cualquiera de las codificaciones vistas (`si/SI/True/1.0`…) o no vistas (`Sí`, `YES`).
- Nulos y valores imposibles, que se tratan como ausentes y se imputan. **Nunca se descarta una instancia.**
- Solo devuelve 422 si la línea no está servida, si el cuerpo no cumple el esquema o si una de las columnas que usa el modelo no aparece en *ninguna* instancia.

**Detalle técnico.** Los artefactos referencian `preprocesamiento` y `modelado` como módulos de primer nivel. Es lo mismo que resuelve el servicio al añadir `src/` a `sys.path`, así que el artefacto carga desde cualquier directorio de trabajo; hay una prueba que lo verifica.

## Registro de decisiones

| # | Hallazgo | Decisión |
|---|---|---|
| 1 | 7 columnas PII ofuscadas (`dni`, `nombre`, …) | Eliminar: sin valor predictivo y sujetas a protección de datos |
| 2 | `usuario_alta_datos` independiente de ambos objetivos (χ² p = 0,48; V ≈ 0) | Eliminar: columna de gestión sin señal ni riesgo de fuga |
| 3 | `id_paciente_proy` | Índice, nunca feature |
| 4 | 4 binarias con hasta 8 codificaciones (`si/SI/True/1.0`…), ~25 % de registros | Unificar a 0/1; un valor irreconocible pasa a nulo (la API nunca falla) |
| 5 | Ordinales con gradientes monótonos con los objetivos | Codificación ordinal (enteros) |
| 6 | 8 % de filas con nulos: bloque de hábitos (376) + patrón anidado de abandono (267 ⊂ 397 ⊂ 657); compatibles con MCAR | Imputar mediana/moda dentro del pipeline (ajustado solo en train) + indicadores `falta_habitos`, `falta_imc` |
| 7 | IMC asimétrico con outliers clínicamente reales (obesidad III) hasta 70 | Conservar hasta 70 (por encima, ver #28); añadir `imc_categoria` (OMS) |
| 8 | Factores de riesgo CV muy asociados a la diabetes | Variable `n_factores_riesgo_cv` (V = 0,38 con diabetes) |
| 9 | Sin multicolinealidad entre los predictores originales (VIF ≤ 1,7) | Se mantienen todos; en modelos lineales, usar variable derivada **o** sus componentes |
| 10 | `diabetes` remuestreada al 33 % | Partición estratificada; probabilidades no poblacionales (limitación) |
| 11 | `dias_salud_fisica_mala`: 60 % ceros, 9 % en 30, sobredispersión ×18, *heaping* | Estratificar por tramos 0 / 1–29 / 30; métrica MAE; valorar modelos *hurdle*/Tweedie |
| 12 | Clustering: continuo dominado por "carga de enfermedad" y "edad cardiometabólica vs malestar" | Variables de salud y hábitos estandarizadas (10 desde la decisión #25); sociodemográficas solo para describir |
| 13 | **Revisión del PC1.** El objetivo de una línea como predictor de la otra no aporta nada: el ROC-AUC no sube con `dias_salud_fisica_mala` en clasificación (+0,0000 y −0,0011) y el MAE empeora entre 0,001 y 0,003 días con `diabetes` en regresión (CV pareada) | **Descartados en ambas líneas.** En cribado el diagnóstico es justo lo desconocido, y exigirlos en la API arriesgaba un 422. Clustering los conserva (describen el perfil) |
| 14 | El modelo solo necesita 18 columnas crudas | Se ajusta con `pp.columnas_crudas`: `feature_names_in_` pide solo eso y el servicio descarta el resto |
| 15 | Ranking de pacientes para citar → la métrica relevante es de orden; la API devuelve probabilidad | Selección por **ROC-AUC**; calidad de la probabilidad con Brier/log-loss; exactitud nunca (el 67 % es trivial) |
| 16 | 7 familias en CV: todas las razonables entre 0,815 y 0,826, diferencias < 1 de entre pliegues | KNN y RF descartados; se ajustan logística + splines (rejilla) y boosting (búsqueda aleatoria) |
| 17 | En CV repetida 5 × 5, el ensamble supera a la logística simple en 21/25 particiones (+0,003 AUC); por separado, logística con *splines* y boosting se quedan en 19/25 y 18/25. Regla fijada de antemano: ≥ 80 % | **Ensamble por voto suave** (logística + splines y boosting) |
| 18 | Probabilidades ya calibradas; la isotónica baja el ROC-AUC (0,8266 frente a 0,8277) y no mejora el Brier | No se recalibra |
| 19 | Con umbral 0,5 solo se detecta el 58 % de los diabéticos; máximo F1 y Youden coinciden en 0,34 (con probabilidades calibradas, Youden cae en la prevalencia) | **Umbral 0,34** (sensibilidad 0,78), fijado dentro del pipeline con `FixedThresholdClassifier`. Se defiende fuera de la muestra en el notebook 03, sección 7.3 |
| 20 | Configuración cerrada con CV y validada una vez en test | El artefacto final se reentrena con los 12 750 pacientes (train + test) |
| 21 | En el PC1 el ZIP llegó sin `data/processed/` ni artefactos | `src/empaquetar.py` los incluye explícitamente y falla si falta algún bloque |
| 22 | Regresión: el boosting con error absoluto predice 0 a todos; los modelos de la media empatan en MAE ≈ 4,26 | Para la mediana, **modelo de dos partes** (¿algún día? y ¿cuántos?) |
| 23 | El MAE del modelo de dos partes baja al subir el umbral, pero solo por predecir más ceros (media predicha de 4,4 a 3,4 días) | **Umbral 0,5 fijo**: es el que corresponde a la mediana por definición, no se ajusta a la métrica. Revisado en la entrega final (#35): se elige por MAE, como el resto de hiperparámetros, y sale 0,7 |
| 24 | En CV 5 × 5, dos partes gana al boosting de Poisson en MAE en 25/25 particiones (−0,58 días); Poisson gana en RMSE y R² | **Dos partes con mediana** para el PC2, por la métrica principal (MAE). Sustituido en la entrega final (#29) |
| 25 | Clustering sin los objetivos: con 5 grupos, mejor silueta (0,184 frente a 0,162), Davies-Bouldin (1,77 frente a 2,00) y estabilidad (0,96 frente a 0,87) | **Se forman sin `diabetes` ni `dias_salud_fisica_mala`**: quedan como validación externa y la API no los exige |
| 26 | Siluetas bajas en todo (0,15–0,24): un continuo. GMM inestable desde 3 grupos (ARI ≤ 0,59); K-means estable (0,80–0,96) | **K-means con 5 grupos**: igual de estable que con 4 (0,96), separa mejor y añade un perfil con sentido clínico (malestar psicológico) |
| 27 | `anadir_features` exigía `ictus`, que el clustering no usa, y el modelo no podía entrenarse solo con sus columnas | Cada variable derivada se calcula solo si están sus columnas de origen |
| 28 | **Entrega final.** 29 IMC entre 71 y 95: tienen un 31 % de diabetes (la media de la muestra) frente al 74 % de los de 50 a 70 (Fisher p = 2·10⁻⁵), menos días de mala salud y valores repetidos | **Error de registro: pasan a nulo** (`RANGO_IMC = (10, 70)`). La logística simple sube de 0,823 a 0,825 de AUC; con los datos limpios la rejilla elige `C = 3` y el umbral queda en 0,34 |
| 29 | El modelo de dos partes predice como si el paciente seguro que tuviera algún día cuando P(días > 0) ≥ 0,5: no es la mediana del paciente | **Distribución de días** (`md.DistribucionDias`), que devuelve la mediana de verdad: MAE 3,44 en CV 5 × 5, gana al de dos partes en 25/25 particiones con el umbral del PC2 (−0,26 días) y en 24/25 con su mejor umbral, 0,7 (−0,11) |
| 30 | Imputar los nulos o dejárselos al boosting (que aprende hacia qué lado mandarlos) | **Nulos al boosting** en regresión: MAE 3,430 frente a 3,444 con los mismos hiperparámetros |
| 31 | El profesor confirma las métricas de la fase competitiva: ROC-AUC sobre la `probabilidad` y MAE en test | Coinciden con las de selección; no cambia ningún modelo. El umbral se defiende aparte (#19) |
| 32 | Más modelos de clasificación en `experimentos/clasificacion_extra.py` (CV 5 × 5): extremadamente aleatorios, red neuronal, logística con interacciones, boosting monótono o con nulos nativos, otros pesos y un tercer modelo | Ninguno mejora el ensamble en más de 0,001 de AUC. El que más sube es añadir una logística con interacciones como tercer modelo (+0,0008, mejor en 22 de 25 particiones), a cambio de 210 columnas más: **se mantiene el ensamble de dos** |
| 33 | Al limpiar el IMC, K-means devuelve los mismos grupos (99,6 % de pacientes en el mismo) pero con otra numeración | Los nombres se asignan por reglas sobre el perfil, no por el número (notebook 05) |
| 34 | `src/empaquetar.py` exigía la carpeta `ejemplos/`, renombrada a `ejemplos_api/`, y fallaba | Arreglado. Un solo comando genera los dos ZIP que pide la entrega (código y pesos), con la misma carpeta raíz y un LEEME en el de pesos |
| 35 | **Misma métrica en la validación cruzada y en la elección del modelo.** Revisado paso a paso: la búsqueda del boosting de Poisson elegía por RMSE y el umbral del modelo de dos partes se fijaba en 0,5 sin mirar el MAE. Además, sklearn activa sola la parada temprana del boosting con más de 10 000 filas: no pasaba en los pliegues (8 160 filas) pero sí al entrenar el modelo final, que apartaba un 10 % de los datos y decidía el número de árboles con la log-loss, así que no era el modelo validado | Todo se elige con **ROC-AUC** en clasificación y **MAE** en regresión: el Poisson y el umbral de dos partes (0,7) por MAE, y la recalibración primero por ROC-AUC. `early_stopping=False` en todos los boosting y dos pruebas que lo comprueban en los artefactos. La validación cruzada y los modelos elegidos no cambian; en test, ROC-AUC 0,826 y MAE 3,49 |
| 36 | El CSV original tiene datos personales (DNI, nombre, teléfono, historia clínica…) y el profesor ya lo tiene | **No va en ningún ZIP.** `src/empaquetar.py` falla si se cuela (también un entorno virtual o una caché) y las pruebas que lo leen se saltan si no está |
| 37 | Con el texto tal y como viene hay 82 filas repetidas, pero al unificar las codificaciones (`si` y `True` ya cuentan igual) salen 140 (1,1 %; 264 filas implicadas). Casi todas son de pacientes sanos: 3 % de diabetes y unos 0 días de mala salud, frente al 33 % y 5 días de la muestra | **Se conservan**: es la respuesta más corriente de la encuesta y dos pacientes pueden contestar igual. Las cifras de calidad de datos se comprueban con 14 `assert` al final del EDA (sección 11) |
| 38 | Se probaron CatBoost, LightGBM, XGBoost y Optuna, y en regresión una mediana por umbrales (un boosting para cada día). Con los datos limpios y las mismas 25 particiones de la CV, la distribución de los días gana a esa mediana en 24 de 25 (MAE 3,439 frente a 3,480). En clasificación ninguna alternativa pasa la regla del 80 % | **Se mantienen el ensamble y la distribución de los días** (`experimentos/`, `regresion_cara_a_cara.py`) |

## Limitaciones conocidas

- La prevalencia de diabetes (33 %) es artificial por el remuestreo: no admite lecturas epidemiológicas y las probabilidades del clasificador no son poblacionales. Para el uso real habría que corregir el *prior*; el umbral se traslada con él y sigue citando a los mismos pacientes (notebook 03, sección 7.3).
- Todos los datos son autorreportados (sesgo de recuerdo, deseabilidad social, redondeo de días). Los cuatro tipos de modelo se quedan en ROC-AUC ≈ 0,82–0,83: el techo parece estar en la información disponible, no en el algoritmo.
- Diseño transversal: las asociaciones no son causales (p. ej. la mala salud percibida es en parte consecuencia de la diabetes).
- El servicio usa la plantilla del profesor (`servicio.py`) sin cambios y cumple el contrato del enunciado (apartado 4.1): recibe todas las columnas originales, sin preprocesar y con los vacíos como `null`.
- Un IMC real por encima de 70 se trataría como si faltara (#28). En estos datos ninguno era creíble; si el consorcio tuviera casos reales, habría que revisar el límite.
- Regresión: lo que devuelve la API es la mediana de cada paciente, que es lo que mide el MAE. Para estimar días totales (planificación) hay que sumar la media esperada (`DistribucionDias.media`), no las medianas.
