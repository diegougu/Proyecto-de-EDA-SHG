"""
Parchea local_hnsw.py de ChromaDB para activar SHG con 3 modos controlados
por variables de entorno:

   SHG_MODE = "off"        -> HNSW normal (no SHG)
   SHG_MODE = "incremental"-> SHG reentrena lote por lote (sin rebuild)
   SHG_MODE = "rebuild"    -> SHG reentrena TODO desde cero en cada lote (full_rebuild=True)

Asi el mismo ChromaDB sirve para comparar las 3 versiones sin reinstalar.
"""
import chromadb, os

p = os.path.join(os.path.dirname(chromadb.__file__),
                 'segment', 'impl', 'vector', 'local_hnsw.py')

with open(p, 'r', encoding='utf-8') as f:
    code = f.read()

# Backup limpio (solo la primera vez)
if not os.path.exists(p + '.bak'):
    with open(p + '.bak', 'w', encoding='utf-8') as f:
        f.write(code)
    print('Backup creado:', p + '.bak')
else:
    print('Backup ya existe (se mantiene el original limpio)')

# Siempre partir del backup limpio para no apilar parches
with open(p + '.bak', 'r', encoding='utf-8') as f:
    code = f.read()

# ---- PARCHE 1: activar SHG al crear el indice (si SHG_MODE != off) ----
target1 = "        self._index = index\n        self._dimensionality = dimensionality"
patch1 = """        self._index = index
        self._dimensionality = dimensionality
        # SHG: activar compresion jerarquica si SHG_MODE no es 'off'
        import os as _os
        if _os.environ.get("SHG_MODE", "off") != "off":
            try:
                index.activar_compresion_shg(2)
                print("[SHG] compresion ACTIVADA  modo=", _os.environ.get("SHG_MODE"))
            except Exception as e:
                print("[SHG] no se pudo activar:", e)"""

code = code.replace(target1, patch1)

# ---- PARCHE 2: reentrenar shortcut tras insertar lote ----
target2 = "            index.add_items(vectors_to_write, labels_to_write)"
patch2 = """            index.add_items(vectors_to_write, labels_to_write)
            # SHG: reentrenar shortcut segun SHG_MODE
            import os as _os2
            _modo = _os2.environ.get("SHG_MODE", "off")
            if _modo != "off":
                try:
                    _full = (_modo == "rebuild")   # rebuild=True solo en modo rebuild
                    index.build_shg_shortcut(5, _full)
                except Exception as e:
                    print("[SHG] no se pudo reentrenar:", e)"""

code = code.replace(target2, patch2)

with open(p, 'w', encoding='utf-8') as f:
    f.write(code)

print('LISTO - local_hnsw.py parcheado (3 modos por SHG_MODE)')
print('  off | incremental | rebuild')