"""Clasifica un archivo CSV de lecturas nuevas sin levantar la API.

Uso:
    python Desafio_Lechuzas/clasificar_lote.py lecturas_nuevas.csv [salida.csv]

El CSV debe traer las columnas Potencia, Radiacion, Temperatura y Temperatura panel
(otras columnas, como id, se conservan). Usa la misma funcion `diagnosticar` que la API,
asi que el preprocesamiento, el modelo y las alertas son identicos.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import REGIMENES_SOLARES, SIN_ALERTA, diagnosticar, validar_lecturas  # noqa: E402

if len(sys.argv) < 2:
    raise SystemExit(__doc__)

entrada = sys.argv[1]
salida = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(entrada)[0] + "_clasificado.csv"

if not os.path.isfile(entrada):
    print(f"[ERROR] No existe el archivo: {entrada}")
    raise SystemExit(1)

try:
    lecturas = pd.read_csv(entrada)
except Exception as exc:
    print(f"[ERROR] No se pudo leer el CSV: {exc}")
    raise SystemExit(1)
lecturas.columns = lecturas.columns.str.strip()
problemas = validar_lecturas(lecturas)
if problemas:
    for problema in problemas:
        print(f"[ERROR] {problema}")
    raise SystemExit(1)
resultado = diagnosticar(lecturas)
resultado.to_csv(salida, index=False)

print(f"[OK] {len(resultado):,} lecturas clasificadas -> {salida}")
for c in range(4):
    print(f"    {c} - {REGIMENES_SOLARES[c]['nombre']}: {(resultado['cluster'] == c).sum():,}")
print(f"    Lecturas con alerta: {(resultado['alerta_operativa'] != SIN_ALERTA).sum():,}")
