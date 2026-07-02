"""
=====================================================================
BENCHMARK ChromaDB sobre el CSV de 100k x 128  (config estilo paper)
=====================================================================
Imita el setup del paper SHG:
  - Recall@20 (k=20, como el paper)
  - search_ef alto (200)
Corre las 3 versiones: HNSW, SHG sin rebuild, SHG con rebuild.
El modo se controla con la variable de entorno SHG_MODE.
Mide: Recall@20, QPS, Latencia (ms), Build time (s)
=====================================================================
"""
import os
import time
import csv
import numpy as np
import chromadb

CSV_PATH = "dataset_embeddings_100k.csv"
N_QUERIES = 200
K = 20            # como el paper
SEARCH_EF = 200   # ef alto

modo = os.environ.get("SHG_MODE", "off")
etiquetas = {
    "off": "HNSW (sin SHG)",
    "incremental": "SHG incremental (sin rebuild)",
    "rebuild": "SHG con rebuild",
}
etiqueta = etiquetas.get(modo, modo)

print("=" * 60)
print(f"  BENCHMARK 100k  [{etiqueta}]  (Recall@{K}, ef={SEARCH_EF})")
print("=" * 60)

print("Cargando dataset...")
data = []
with open(CSV_PATH, "r") as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        data.append([float(x) for x in row])
data = np.array(data, dtype=np.float32)
N, DIM = data.shape
print(f"  {N} vectores x {DIM} dimensiones")

print("Insertando en ChromaDB...")
client = chromadb.Client()
col = client.create_collection(
    f"bench100k_{modo}",
    metadata={"hnsw:search_ef": SEARCH_EF, "hnsw:space": "l2"}
)
ids = [str(i) for i in range(N)]
t_build_ini = time.time()
batch = 5000
for i in range(0, N, batch):
    col.add(embeddings=data[i:i+batch].tolist(), ids=ids[i:i+batch])
    if i % 25000 == 0 and i > 0:
        print(f"    insertados {i}/{N}...")
t_build = time.time() - t_build_ini
print(f"  Build: {t_build:.2f} s")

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

with open(f"res100k_{modo}.txt", "w") as f:
    f.write(f"{etiqueta}\n")
    f.write(f"recall={recall:.4f}\n")
    f.write(f"qps={qps:.1f}\n")
    f.write(f"latencia_ms={latencia_ms:.3f}\n")
    f.write(f"build_s={t_build:.2f}\n")
print("guardado.")