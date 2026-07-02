import hnswlib
import numpy as np

dim = 64
n = 10000
data = np.random.rand(n, dim).astype(np.float32)

p = hnswlib.Index(space='l2', dim=dim)
p.init_index(max_elements=n, ef_construction=200, M=32)
p.activar_compresion_shg(eta=2)
print('SHG activado:', p.shg_is_enabled())

p.add_items(data)
print('add_items OK')

p.build_shg_shortcut(k_density=5)
print('Shortcut entrenado:', p.shg_is_trained())
print('Muestras:', p.datasetS_tam())

p.set_ef(50)
labels, distances = p.knn_query(data[:10], k=5)
print('Query OK, shape:', labels.shape)
print('DIA 2 COMPLETADO')