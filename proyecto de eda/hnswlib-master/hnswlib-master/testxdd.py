import hnswlib
import numpy as np

dim = 64
n = 20000
data = np.random.rand(n, dim).astype(np.float32)

p = hnswlib.Index(space='l2', dim=dim)
p.init_index(max_elements=n, ef_construction=200, M=48)
p.activar_compresion_shg(eta=2)
p.add_items(data)
p.build_shg_shortcut(k_density=5)

print('=== VALIDACION DATASET S ===')
print('Shortcut entrenado:', p.shg_is_trained())
print('Total muestras:', p.datasetS_tam())

samples = p.shg_get_samples()
print('\nPrimeras muestras (distancia, niveles_saltados):')
for i, (dist, h) in enumerate(samples[:15]):
    print(f'  {i+1}: dist={dist:.4f}  skip={h}')

if samples:
    dists = [s[0] for s in samples]
    skips = [s[1] for s in samples]
    print(f'\nRango distancias: [{min(dists):.3f}, {max(dists):.3f}]')
    print(f'Niveles saltados: min={min(skips)}, max={max(skips)}')
    print(f'Skip promedio: {sum(skips)/len(skips):.2f}')

# Probar el modelo
p.set_ef(50)
labels, distances = p.knn_query(data[:100], k=10)
print(f'\nQuery OK sobre 100 vectores, shape: {labels.shape}')
print('DIA 3 COMPLETADO')
