"""
Genera un dataset sintetico de embeddings de 100k y lo guarda en CSV.
- 100000 puntos
- 128 dimensiones
- Datos aleatorios puros (mismo estilo que el de 10k)
"""
import numpy as np
import csv

N = 100000
DIM = 128
SEED = 42

np.random.seed(SEED)
data = np.random.rand(N, DIM).astype(np.float32)

salida = "dataset_embeddings_100k.csv"
header = [f"dim_{j}" for j in range(DIM)]

with open(salida, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    for i in range(N):
        writer.writerow(data[i].tolist())

print(f"Dataset generado: {salida}")
print(f"  Puntos: {N}")
print(f"  Dimensiones: {DIM}")
print(f"  Tipo: aleatorio puro")
