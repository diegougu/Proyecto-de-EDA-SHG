"""
=====================================================================
BENCHMARK ChromaDB - un nivel por corrida
=====================================================================
El nivel y modo se controlan por variables de entorno:
  SHG_MODE  = off | incremental | rebuild
  BENCH_N   = cuantos vectores usar
  BENCH_SRC = csv | sift | deep   (de donde sacar los datos)

Mide: Recall@10, QPS, Latencia (ms), Build time (s)
=====================================================================
"""
import os
import time
import csv
import numpy as np
import chromadb

# ---- Config por variables de entorno ----
modo = os.environ.get("SHG_MODE", "off")
N = int(os.environ.get("BENCH_N", "10000"))
SRC = os.environ.get("BENCH_SRC", "csv")

N_QUERIES = 200
K = 10

etiquetas = {
    "off": "HNSW (sin SHG)",
    "incremental": "SHG incremental (sin rebuild)",
    "rebuild": "SHG con rebuild",
}
etiqueta = etiquetas.get(modo, modo)

print("=" * 60)
print(f"  [{etiqueta}]  N={N}  fuente={SRC}")
print("=" * 60)

# ---- 1. Cargar datos segun la fuente ----
print("Cargando datos...")
if SRC == "csv":
    data = []
    with open("dataset_embeddings.csv", "r") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            data.append([float(x) for x in row])
    data = np.array(data, dtype=np.float32)[:N]

elif SRC == "sift":
    import h5py
    with h5py.File("sift-128-euclidean.hdf5", "r") as f:
        data = np.array(f["train"][:N], dtype=np.float32)

elif SRC == "deep":
    import h5py
    with h5py.File("deep-image-96-angular.hdf5", "r") as f:
        data = np.array(f["train"][:N], dtype=np.float32)

N, DIM = data.shape
print(f"  {N} vectores x {DIM} dimensiones")

# ---- 2. Insertar en ChromaDB ----
print("Insertando en ChromaDB...")
client = chromadb.Client()
col = client.create_collection(f"bench_{modo}_{N}")
ids = [str(i) for i in range(N)]
t_build_ini = time.time()
batch = 5000
for i in range(0, N, batch):
    col.add(embeddings=data[i:i+batch].tolist(), ids=ids[i:i+batch])
    if i % 50000 == 0 and i > 0:
        print(f"    insertados {i}/{N}...")
t_build = time.time() - t_build_ini
print(f"  Build: {t_build:.2f} s")

# ---- 3. Ground truth (fuerza bruta sobre subconjunto de queries) ----
print("Ground truth...")
np.random.seed(123)
query_idx = np.random.choice(N, size=N_QUERIES, replace=False)
queries = data[query_idx]
ground_truth = []
for q in queries:
    diffs = data - q
    dists = np.einsum('ij,ij->i', diffs, diffs)
    vecinos = np.argsort(dists)[:K]
    ground_truth.append(set(int(x) for x in vecinos))

# ---- 4. Queries + medir ----
print("Queries...")
aciertos = 0
total = 0
t_query_ini = time.time()
for i, q in enumerate(queries):
    res = col.query(query_embeddings=[q.tolist()], n_results=K)
    encontrados = set(int(x) for x in res["ids"][0])
    aciertos += len(encontrados & ground_truth[i])
    total += K
t_query = time.time() - t_query_ini

recall = aciertos / total
qps = N_QUERIES / t_query
latencia_ms = (t_query / N_QUERIES) * 1000

print()
print(f"  Recall@{K}  : {recall:.4f}")
print(f"  QPS       : {qps:.1f}")
print(f"  Latencia  : {latencia_ms:.3f} ms")
print(f"  Build     : {t_build:.2f} s")

# guardar resultado
with open(f"res_{N}_{modo}.txt", "w") as f:
    f.write(f"{etiqueta}\n")
    f.write(f"recall={recall:.4f}\n")
    f.write(f"qps={qps:.1f}\n")
    f.write(f"latencia_ms={latencia_ms:.3f}\n")
    f.write(f"build_s={t_build:.2f}\n")
print("guardado.")