import hnswlib
import numpy as np
import time

dim = 64
n = 20000
nq = 500
k = 10

np.random.seed(42)
data = np.random.rand(n, dim).astype(np.float32)
queries = np.random.rand(nq, dim).astype(np.float32)

# Ground truth con fuerza bruta
print('Calculando ground truth...')
gt = np.zeros((nq, k), dtype=int)
for i in range(nq):
    dists = np.sum((data - queries[i])**2, axis=1)
    gt[i] = np.argsort(dists)[:k]

def recall(approx, truth):
    total = 0
    for i in range(len(truth)):
        total += len(set(approx[i]) & set(truth[i]))
    return total / (len(truth) * k)

# ---- HNSW ORIGINAL (sin SHG) ----
p1 = hnswlib.Index(space='l2', dim=dim)
p1.init_index(max_elements=n, ef_construction=200, M=48)
p1.add_items(data)
p1.set_ef(50)

t0 = time.time()
lab1, _ = p1.knn_query(queries, k=k)
t1 = time.time()
r1 = recall(lab1, gt)
print(f'\n--- HNSW ORIGINAL ---')
print(f'Tiempo: {(t1-t0)*1000:.1f} ms | Recall: {r1:.4f}')

# ---- SHG ----
p2 = hnswlib.Index(space='l2', dim=dim)
p2.init_index(max_elements=n, ef_construction=200, M=48)
p2.activar_compresion_shg(eta=2)
p2.add_items(data)
p2.build_shg_shortcut(k_density=5)
p2.set_ef(50)

t0 = time.time()
lab2, _ = p2.knn_query(queries, k=k)
t1 = time.time()
r2 = recall(lab2, gt)
print(f'\n--- SHG ---')
print(f'Tiempo: {(t1-t0)*1000:.1f} ms | Recall: {r2:.4f}')
print(f'Muestras entrenamiento: {p2.datasetS_tam()}')

print(f'\n=== RESULTADO ===')
print(f'Speedup: {((t1-t0))/((t1-t0)):.2f}x (ver tiempos arriba)')
print('DIA 4 COMPLETADO')
