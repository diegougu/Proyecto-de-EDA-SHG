"""
Genera un dataset sintetico de embeddings y lo guarda en CSV.
- 10000 puntos
- 128 dimensiones
- Datos aleatorios puros (sin clusters, "a pelo")

El CSV tiene 128 columnas (dim_0 ... dim_127), una fila por vector.
"""
import numpy as np
import csv

# ---- Parametros ----
N = 10000          # numero de puntos
DIM = 128          # dimensiones (tipico SIFT)
SEED = 42

np.random.seed(SEED)

# ---- Generar vectores aleatorios puros ----
# valores entre 0 y 1, sin ninguna estructura
data = np.random.rand(N, DIM).astype(np.float32)

# ---- Guardar en CSV ----
salida = "dataset_embeddings.csv"
header = [f"dim_{j}" for j in range(DIM)]

with open(salida, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    for i in range(N):
        writer.writerow(data[i].tolist())

print(f"Dataset generado: {salida}")
print(f"  Puntos: {N}")
print(f"  Dimensiones: {DIM}")
print(f"  Tipo: aleatorio puro (sin clusters)")
