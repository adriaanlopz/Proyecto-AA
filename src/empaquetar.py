"""Genera los dos ZIP de la entrega final: el código fuente y los pesos de los modelos.

Uso, desde la raíz del repositorio:

    python src/empaquetar.py                    # → entregas/equipo1_codigo.zip y equipo1_pesos.zip
    python src/empaquetar.py --nombre PC2       # → entregas/PC2_codigo.zip y PC2_pesos.zip

El enunciado pide el código y los pesos en dos archivos separados. Los dos comparten la
carpeta raíz `proyecto_diabetes/`, así que al descomprimir uno encima del otro queda el
proyecto completo.

- **Código**: notebooks, `src/`, pruebas, experimentos, datos ya procesados, figuras y métricas.
- **Pesos**: los tres artefactos de `artifacts/` y lo mínimo para servirlos por sí solos:
  `servicio.py`, los módulos que el Pipeline necesita importar al cargarse
  (`preprocesamiento.py` y `modelado.py`), `requirements.txt` y las peticiones de ejemplo.

El CSV original (`proy_diabetes_dev.csv`) no entra en ningún ZIP: contiene datos personales
y el profesor ya lo tiene. Para volver a ejecutar el notebook 02 basta con copiarlo en la raíz.

En el PC1 el ZIP llegó sin `data/processed/` ni los artefactos. Por eso el script incluye cada
bloque de forma explícita y **falla** si falta alguno.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "entregas"
CARPETA = "proyecto_diabetes"
# Nada de esto puede acabar en un ZIP (datos personales, entornos, cachés y entregas anteriores)
PROHIBIDOS = ("proy_diabetes_dev.csv", "Proyecto.pdf", ".venv", "__pycache__", ".ipynb_checkpoints", "entregas/")

# (patrón glob relativo a la raíz, ¿obligatorio?)
CODIGO = [
    ("README.md", True),
    ("requirements.txt", True),
    ("src/*.py", True),
    ("notebooks/*.ipynb", True),
    ("tests/*.py", True),
    ("ejemplos_api/*.json", True),
    ("experimentos/*.py", True),
    ("experimentos/*.md", True),
    ("experimentos/*.txt", True),
    ("experimentos/resultados/*.txt", True),
    ("data/processed/**/*.parquet", True),
    ("data/processed/*.csv", True),
    ("models/preprocesadores/*.joblib", True),
    ("reports/figures/*.png", True),
    ("reports/*.json", True),
    ("reports/*.csv", True),
]

PESOS = [
    ("artifacts/*.joblib", True),
    ("artifacts/*.json", True),
    ("src/__init__.py", True),
    ("src/servicio.py", True),
    ("src/preprocesamiento.py", True),
    ("src/modelado.py", True),
    ("requirements.txt", True),
    ("ejemplos_api/*.json", True),
]

LEEME_PESOS = """# Pesos de los modelos finales (Equipo 1)

Artefactos que sirve la API común, uno por línea de trabajo. Cada uno es un Pipeline completo
de scikit-learn (preprocesado + modelo), reentrenado con los 12 750 pacientes de desarrollo.

| Archivo | Línea | Modelo |
|---|---|---|
| artifacts/proy_modelo_clasificacion.joblib | clasificacion | Votación de regresión logística y boosting, umbral 0,34 |
| artifacts/proy_modelo_regresion.joblib | regresion | Distribución de los días de cada paciente y su mediana |
| artifacts/proy_modelo_clusterizacion.joblib | clusterizacion | K-means |

Cada `.json` guarda la versión, las librerías y las métricas del artefacto.

Los Pipelines usan transformadores propios, así que al cargarlos Python tiene que poder
importar `src/preprocesamiento.py` y `src/modelado.py`. Por eso van en este mismo ZIP.

## Levantar el servicio solo con este ZIP

```bash
python -m venv .venv
.venv\\Scripts\\python -m pip install -r requirements.txt
cd src
..\\.venv\\Scripts\\python -m uvicorn servicio:app --host 0.0.0.0 --port 8000
```

Después, `GET http://localhost:8000/health` y `POST /predict` con cualquiera de las
peticiones de `ejemplos_api/`.
"""


def recopilar(contenido: list[tuple[str, bool]], nombre_bloque: str) -> list[Path]:
    archivos, faltan = [], []
    for patron, obligatorio in contenido:
        encontrados = sorted(p for p in RAIZ.glob(patron) if p.is_file())
        if obligatorio and not encontrados:
            faltan.append(patron)
        archivos.extend(encontrados)
    if faltan:
        raise SystemExit(
            f"ERROR: faltan bloques obligatorios en el ZIP de {nombre_bloque}: " + ", ".join(faltan)
            + "\nEjecutar antes los notebooks 02 a 05 y `python src/entrenar.py <linea>`."
        )
    archivos = list(dict.fromkeys(archivos))
    for archivo in archivos:
        if any(p in archivo.relative_to(RAIZ).as_posix() for p in PROHIBIDOS):
            raise SystemExit(f"ERROR: {archivo.relative_to(RAIZ)} no puede ir en la entrega")
    return archivos


def escribir_zip(ruta_zip: Path, archivos: list[Path], extra: dict[str, str] | None = None) -> list[str]:
    with zipfile.ZipFile(ruta_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for archivo in archivos:
            zf.write(archivo, f"{CARPETA}/{archivo.relative_to(RAIZ).as_posix()}")
        for nombre, texto in (extra or {}).items():
            zf.writestr(f"{CARPETA}/{nombre}", texto)
    with zipfile.ZipFile(ruta_zip) as zf:
        return zf.namelist()


def resumen(ruta_zip: Path, nombres: list[str]) -> None:
    print(f"[OK] {ruta_zip.relative_to(RAIZ)}: {len(nombres)} archivos, {ruta_zip.stat().st_size / 1e6:.1f} MB")
    carpetas: dict[str, int] = {}
    for n in nombres:
        carpeta = "/".join(n.split("/")[1:-1]) or "(raíz)"
        carpetas[carpeta] = carpetas.get(carpeta, 0) + 1
    for carpeta, n in sorted(carpetas.items()):
        print(f"     {carpeta:<35} {n:>3} archivos")


def empaquetar(nombre: str) -> tuple[Path, Path]:
    codigo = recopilar(CODIGO, "código")
    pesos = recopilar(PESOS, "pesos")
    DESTINO.mkdir(exist_ok=True)

    zip_codigo = DESTINO / f"{nombre}_codigo.zip"
    nombres = escribir_zip(zip_codigo, codigo)
    for bloque in ("data/processed/", "models/preprocesadores/", "notebooks/", "src/servicio.py", "requirements.txt"):
        assert any(f"/{bloque}" in n for n in nombres), f"El ZIP de código no contiene {bloque}"
    assert not any("/artifacts/" in n for n in nombres), "Los pesos van en su propio ZIP"
    resumen(zip_codigo, nombres)

    zip_pesos = DESTINO / f"{nombre}_pesos.zip"
    nombres = escribir_zip(zip_pesos, pesos, {"LEEME.md": LEEME_PESOS})
    for linea in ("clasificacion", "regresion", "clusterizacion"):
        assert f"{CARPETA}/artifacts/proy_modelo_{linea}.joblib" in nombres, f"Falta el artefacto de {linea}"
    resumen(zip_pesos, nombres)
    return zip_codigo, zip_pesos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nombre", default="equipo1", help="prefijo de los ZIP (sin extensión)")
    empaquetar(parser.parse_args().nombre)


if __name__ == "__main__":
    main()
