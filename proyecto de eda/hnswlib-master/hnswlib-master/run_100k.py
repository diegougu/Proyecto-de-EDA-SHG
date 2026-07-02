"""
Lanzador: corre benchmark_100k.py 3 veces (HNSW, SHG sin rebuild, SHG con rebuild)
sobre el CSV de 100k y arma la tabla comparativa.

USO:  python run_100k.py
"""
import subprocess
import sys
import os

def correr(modo):
    env = os.environ.copy()
    env["SHG_MODE"] = modo
    subprocess.run([sys.executable, "benchmark_100k.py"], env=env, check=True)

def leer(archivo):
    d = {}
    with open(archivo) as f:
        lineas = f.readlines()
    d["etiqueta"] = lineas[0].strip()
    for ln in lineas[1:]:
        k, v = ln.strip().split("=")
        d[k] = v
    return d

print("\n##### HNSW (sin SHG) #####\n")
correr("off")
print("\n##### SHG incremental (sin rebuild) #####\n")
correr("incremental")
print("\n##### SHG con rebuild #####\n")
correr("rebuild")

hnsw = leer("res100k_off.txt")
inc = leer("res100k_incremental.txt")
reb = leer("res100k_rebuild.txt")

print("\n")
print("=" * 84)
print("       TABLA COMPARATIVA 100k (para el informe)  -  Recall@20")
print("=" * 84)
print(f"{'Metrica':<16}{'HNSW':<22}{'SHG sin rebuild':<24}{'SHG con rebuild':<22}")
print("-" * 84)
print(f"{'Recall@20':<16}{hnsw['recall']:<22}{inc['recall']:<24}{reb['recall']:<22}")
print(f"{'QPS':<16}{hnsw['qps']:<22}{inc['qps']:<24}{reb['qps']:<22}")
print(f"{'Latencia(ms)':<16}{hnsw['latencia_ms']:<22}{inc['latencia_ms']:<24}{reb['latencia_ms']:<22}")
print(f"{'Build(s)':<16}{hnsw['build_s']:<22}{inc['build_s']:<24}{reb['build_s']:<22}")
print("=" * 84)

with open("comparativa_100k.csv", "w", newline="") as f:
    f.write("metrica,HNSW,SHG_sin_rebuild,SHG_con_rebuild\n")
    f.write(f"recall@20,{hnsw['recall']},{inc['recall']},{reb['recall']}\n")
    f.write(f"qps,{hnsw['qps']},{inc['qps']},{reb['qps']}\n")
    f.write(f"latencia_ms,{hnsw['latencia_ms']},{inc['latencia_ms']},{reb['latencia_ms']}\n")
    f.write(f"build_s,{hnsw['build_s']},{inc['build_s']},{reb['build_s']}\n")

print("\nGuardado en comparativa_100k.csv")