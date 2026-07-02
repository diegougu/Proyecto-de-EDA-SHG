import chromadb, os

# Localizar el archivo local_hnsw.py de ChromaDB
p = os.path.join(os.path.dirname(chromadb.__file__),
                 'segment', 'impl', 'vector', 'local_hnsw.py')

with open(p, 'r', encoding='utf-8') as f:
    code = f.read()

# Backup por seguridad
with open(p + '.bak', 'w', encoding='utf-8') as f:
    f.write(code)
print('Backup creado:', p + '.bak')

# ---- PARCHE 1: activar SHG al crear el indice ----
target1 = "        self._index = index\n        self._dimensionality = dimensionality"
patch1 = """        self._index = index
        self._dimensionality = dimensionality
        # SHG: activar compresion jerarquica
        try:
            index.activar_compresion_shg(2)
            print("[SHG] compresion activada en el indice de ChromaDB")
        except Exception as e:
            print("[SHG] no se pudo activar:", e)"""

if "activar_compresion_shg" not in code:
    code = code.replace(target1, patch1)
    print('Parche 1 aplicado (activar_compresion_shg)')
else:
    print('Parche 1 ya estaba aplicado')

# ---- PARCHE 2: reentrenar shortcut tras insertar lote ----
target2 = "            index.add_items(vectors_to_write, labels_to_write)"
patch2 = """            index.add_items(vectors_to_write, labels_to_write)
            # SHG: reentrenar el shortcut de forma incremental
            try:
                index.build_shg_shortcut(5, False)
                print("[SHG] shortcut reentrenado. entrenado=", index.shg_is_trained(),
                      "muestras=", index.datasetS_tam())
            except Exception as e:
                print("[SHG] no se pudo reentrenar:", e)"""

if "build_shg_shortcut" not in code:
    code = code.replace(target2, patch2)
    print('Parche 2 aplicado (build_shg_shortcut)')
else:
    print('Parche 2 ya estaba aplicado')

with open(p, 'w', encoding='utf-8') as f:
    f.write(code)

print('LISTO - local_hnsw.py parcheado') 
