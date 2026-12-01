"""Clasifica un archivo CSV de lecturas nuevas sin levantar la API.

Uso:
    python Desafio_Lechuzas/clasificar_lote.py lecturas_nuevas.csv [salida.csv]

El CSV debe traer las columnas Potencia, Radiacion, Temperatura y Temperatura panel
(otras columnas, como id, se conservan). Usa la misma función `diagnosticar` que la API,
así que el preprocesamiento, el modelo y las alertas son idénticos.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import REGIMENES_SOLARES, SIN_ALERTA, diagnosticar  # noqa: E402

if len(sys.argv) < 2:
    raise SystemExit(__doc__)

entrada = sys.argv[1]
salida = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(entrada)[0] + "_clasificado.csv"

lecturas = pd.read_csv(entrada)
lecturas.columns = lecturas.columns.str.strip()
resultado = diagnosticar(lecturas)
resultado.to_csv(salida, index=False)

print(f"[OK] {len(resultado):,} lecturas clasificadas -> {salida}")
for c in range(4):
    print(f"    {c} · {REGIMENES_SOLARES[c]['nombre']}: {(resultado['cluster'] == c).sum():,}")
print(f"    Lecturas con alerta: {(resultado['alerta_operativa'] != SIN_ALERTA).sum():,}")
