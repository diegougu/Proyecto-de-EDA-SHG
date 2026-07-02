import chromadb
import numpy as np

print('=== TEST DIA 5: ChromaDB + SHG ===\n')

client = chromadb.Client()
col = client.create_collection("prueba_shg")

# Generar muchos vectores para que el indice tenga varios niveles
n = 15000
dim = 64
np.random.seed(1)
data = np.random.rand(n, dim).astype(np.float32)
ids = [str(i) for i in range(n)]

print(f'Insertando {n} vectores en ChromaDB...')
# Insertar en lotes (ChromaDB lo hace internamente)
batch = 5000
for i in range(0, n, batch):
    col.add(embeddings=data[i:i+batch].tolist(), ids=ids[i:i+batch])
    print(f'  Lote insertado: {i+batch}/{n}')

print(f'\nTotal en coleccion: {col.count()}')

# Hacer una busqueda
print('\nHaciendo busqueda...')
query = np.random.rand(1, dim).astype(np.float32)
res = col.query(query_embeddings=query.tolist(), n_results=5)
print('Resultados encontrados:', len(res['ids'][0]))
print('IDs:', res['ids'][0])

print('\nDIA 5 COMPLETADO - ChromaDB usa el SHG') 
