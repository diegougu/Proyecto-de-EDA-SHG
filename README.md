# Proyecto SHG sobre chroma-hnswlib + ChromaDB

Implementación del índice **SHG (Skip-based Hierarchical Graph)** sobre el fork
`chroma-hnswlib`, integrado en ChromaDB. Añade compresión jerárquica de vectores y
atajos aprendidos (learned shortcuts) al algoritmo HNSW.

---

## 1. Requisitos previos

Antes de empezar necesitas tener instalado:

- **Windows 10/11** (estas instrucciones son para Windows)
- **Python 3.11** — descargar de https://www.python.org/downloads/
- **Visual Studio 2022** con el componente **"Desarrollo para el escritorio con C++"**
  (incluye el compilador MSVC). Descargar de https://visualstudio.microsoft.com/
- **Git** (opcional, para clonar) — https://git-scm.com/

> **IMPORTANTE:** la compilación del código C++ SIEMPRE debe hacerse desde la consola
> **"x64 Native Tools Command Prompt for VS 2022"** (búscala en el menú inicio). Si usas
> una consola normal (cmd o PowerPoint), el compilador no estará disponible y fallará.

---

## 2. Obtener el proyecto

Descarga o copia la carpeta del proyecto a una ubicación conocida, por ejemplo:

```
C:\Users\TU_USUARIO\Documents\proyecto de eda\hnswlib-master\hnswlib-master
```

La carpeta debe contener, entre otros:
- `hnswlib/` — el código C++ (aquí está `hnswalg.h` con toda la implementación de SHG)
- `python_bindings/` — los bindings a Python (`bindings.cpp`)
- `setup.py`, `pyproject.toml` — para compilar
- Los scripts de benchmark (`benchmark_10k.py`, `run_10k.py`, etc.)

---

## 3. Instalar dependencias de Python

Abre una consola normal y ejecuta:

```
pip install numpy h5py
pip install "chromadb==0.5.11"
```

> Usamos **ChromaDB 0.5.11** específicamente porque es la última versión que utiliza
> `chroma-hnswlib` en Python (las versiones más nuevas usan un motor en Rust que no
> emplea nuestro código C++).

---

## 4. Compilar el proyecto (chroma-hnswlib con SHG)

1. Abre **"x64 Native Tools Command Prompt for VS 2022"** (¡no una consola normal!).

2. Navega a la carpeta del proyecto:
   ```
   cd "C:\Users\TU_USUARIO\Documents\proyecto de eda\hnswlib-master\hnswlib-master"
   ```

3. Compila e instala en modo editable:
   ```
   pip install -e . --no-build-isolation
   ```

Si todo va bien, verás que termina sin errores (pueden aparecer *warnings*, son normales).
Cada vez que modifiques el código C++ (`hnswalg.h` o `bindings.cpp`), debes **volver a
ejecutar este comando** para recompilar.

---

## 5. (Solo si reinstalas ChromaDB) Volver a enlazar chroma-hnswlib

Si en algún momento reinstalas ChromaDB, este puede sobrescribir nuestra versión compilada.
Para volver a dejar la nuestra:

```
pip install "chromadb==0.5.11"
pip install -e . --no-build-isolation --force-reinstall --no-deps
```

Y luego vuelve a aplicar el parche (paso 7).

---

## 6. Preparar los datasets

El proyecto usa tres tipos de datos según el experimento:

| Experimento | Dataset | Cómo obtenerlo |
|-------------|---------|----------------|
| 10k vectores  | `dataset_embeddings.csv` | ya incluido, o generar con `python generar_dataset.py` |
| 100k vectores | `dataset_embeddings_100k.csv` | generar con `python generar_dataset_100k.py` |
| (opcional) SIFT | `sift-128-euclidean.hdf5` | descargar de http://ann-benchmarks.com/sift-128-euclidean.hdf5 |
| (opcional) DEEP | `deep-image-96-angular.hdf5` | descargar de http://ann-benchmarks.com/deep-image-96-angular.hdf5 |

Para generar el dataset de 100k (tarda un poco, son 100 000 filas):
```
python generar_dataset_100k.py
```

---

## 7. Aplicar el parche de integración con ChromaDB

El parche modifica el archivo interno de ChromaDB para que active el SHG. Ejecuta:

```
python parche_chroma_benchmark.py
```

Esto crea una copia de seguridad (`.bak`) y aplica los cambios necesarios. Controla el
comportamiento del SHG mediante la variable de entorno `SHG_MODE`:
- `off` — HNSW normal (sin SHG)
- `incremental` — SHG sin reconstrucción
- `rebuild` — SHG con reconstrucción completa

> Los mensajes tipo *"Failed to send telemetry event"* que puedan aparecer son inofensivos
> (un bug de telemetría de la versión antigua de ChromaDB) y no afectan los resultados.

---

## 8. Ejecutar los benchmarks

Cada benchmark corre automáticamente las tres versiones (HNSW, SHG sin rebuild, SHG con
rebuild) y genera una tabla comparativa más un archivo CSV con los resultados.

**Experimento de 10 000 vectores:**
```
python run_10k.py
```
Genera `comparativa_10k.csv`.

**Experimento de 100 000 vectores:**
```
python run_100k.py
```
Genera `comparativa_100k.csv`.

Cada corrida mide: **Recall@20**, **QPS** (consultas por segundo), **latencia (ms)** y
**tiempo de construcción (s)**.

---

## 9. Orden resumido (todo de una)

Si ya tienes todo instalado y compilado, la secuencia para correr un experimento es:

```
python generar_dataset_100k.py      (solo la primera vez, para el de 100k)
python parche_chroma_benchmark.py   (aplica el parche)
python run_100k.py                  (corre el benchmark)
```

---

## 10. Estructura de archivos relevante

```
hnswlib-master/
├── hnswlib/
│   └── hnswalg.h                    <- TODO el código de SHG está aquí
├── python_bindings/
│   └── bindings.cpp                 <- expone los metodos de SHG a Python
├── generar_dataset.py               <- genera el CSV de 10k
├── generar_dataset_100k.py          <- genera el CSV de 100k
├── parche_chroma_benchmark.py       <- parche para ChromaDB (3 modos)
├── benchmark_10k.py                 <- benchmark de 10k
├── run_10k.py                       <- lanzador de 10k (las 3 versiones)
├── benchmark_100k.py                <- benchmark de 100k
├── run_100k.py                      <- lanzador de 100k (las 3 versiones)
├── comparativa_10k.csv              <- resultados de 10k (se genera)
└── comparativa_100k.csv             <- resultados de 100k (se genera)
```

---

## Notas

- El SHG vive solo en memoria: no se guarda en disco. Si se persiste el índice y se recarga,
  hay que reconstruir el atajo llamando de nuevo a `build_shg_shortcut`.
- Toda la lógica de SHG está en `hnswalg.h`; `bindings.cpp` solo actúa como puente hacia Python.
- Para más detalle sobre el funcionamiento interno, ver el reporte técnico (`reporte_v2.pdf`).
