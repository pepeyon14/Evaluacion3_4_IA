"""Ilustración del enfoque jerárquico para el mapa conceptual (no forma parte de la solución).

La solución implementada usa un único algoritmo de agrupamiento: K-Means (01_clusterizacion_y_eda.py).
Este script solo dibuja un dendrograma (enlace Ward) sobre una muestra de 5.000 lecturas para
contrastar en la práctica lo que el mapa conceptual dice en teoría: el jerárquico completo no es
viable con 105.216 filas (matriz de distancias de ~88 GB) y su árbol se compara con las etiquetas
de K-Means. Bajo cada hoja se muestra qué regímenes de K-Means contiene.
Requiere haber ejecutado 01_clusterizacion_y_eda.py.
"""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, to_tree
from sklearn.metrics import adjusted_rand_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE_DIR, "graficos", "presentacion", "dendrograma.png")
VARIABLES = ["Potencia", "Radiacion", "Temperatura", "Temperatura panel"]
TAMANO_MUESTRA = 5000
HOJAS = 30

INK, MUTED, LINE, ALERT, GRIS = "#142c29", "#4a625e", "#d5ded5", "#c8553d", "#9fbab2"
COLORES = {0: "#10362f", 1: "#6fa596", 2: "#e0a93c", 3: "#c8553d"}
NOMBRES = {0: "Noche fría", 1: "Noche templada", 2: "Generación media", 3: "Generación pico"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 15, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": LINE, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "none",
    "axes.facecolor": "none", "savefig.transparent": True,
})

df = pd.read_csv(os.path.join(BASE_DIR, "10 - lechuzas_etiquetado.csv"))
muestra = df.sample(TAMANO_MUESTRA, random_state=42).reset_index(drop=True)
kmeans = muestra["cluster"].to_numpy()
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler_kmeans.pkl"))
X = scaler.transform(muestra[VARIABLES].values)

Z = linkage(X, method="ward")
n = len(X)
jerarquico = fcluster(Z, t=4, criterion="maxclust")
corte = (Z[-4, 2] + Z[-3, 2]) / 2
_, nodos = to_tree(Z, rd=True)

# Cada grupo jerárquico toma el color del régimen de K-Means que domina en él
dominante = {g: int(pd.Series(kmeans[jerarquico == g]).mode()[0]) for g in np.unique(jerarquico)}


def miembros(nodo_id):
    return nodos[nodo_id].pre_order()


def color_enlace(nodo_id):
    if nodo_id >= n and Z[nodo_id - n, 2] > corte:
        return GRIS
    return COLORES[dominante[jerarquico[miembros(nodo_id)[0]]]]


fig, (ax, franja) = plt.subplots(2, 1, figsize=(14, 5.4), sharex=True,
                                gridspec_kw={"height_ratios": [3.6, 1], "hspace": 0.05})
R = dendrogram(Z, truncate_mode="lastp", p=HOJAS, link_color_func=color_enlace,
               no_labels=True, ax=ax)
for coll in ax.collections:
    coll.set_linewidth(2)
for linea in ax.get_lines():
    linea.set_linewidth(2)

# Corte en 4 grupos
ax.axhline(corte, color=ALERT, linestyle="--", linewidth=1.4, zorder=0)
ax.text(2, corte + 2, "corte en 4 grupos", color=ALERT, ha="left", va="bottom",
        fontsize=14, fontweight="bold")

# Nombre de cada grupo sobre su rama principal
for color_rama, (codigo, nombre) in [(COLORES[c], (c, NOMBRES[c])) for c in sorted(set(dominante.values()))]:
    tramos = [(ic, dc) for ic, dc, col in zip(R["icoord"], R["dcoord"], R["color_list"]) if col == color_rama]
    if not tramos:
        continue
    ic, dc = max(tramos, key=lambda t: t[1][1])
    ax.text((ic[1] + ic[2]) / 2 + 3, dc[1] + 1.5, nombre, ha="left", va="bottom", fontsize=15,
            fontweight="bold", color=color_rama,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

# Primera división (la fusión más alta)
ic_top, dc_top = max(zip(R["icoord"], R["dcoord"]), key=lambda t: t[1][1])
ax.text((ic_top[1] + ic_top[2]) / 2, dc_top[1] + 8, "Primera división", ha="center", va="bottom",
        fontsize=15, fontweight="bold", color=INK)
ax.text(ic_top[1] - 3, dc_top[1] - 12, "sin sol", ha="right", fontsize=14, color=MUTED)
ax.text(ic_top[2] + 3, dc_top[1] - 12, "con sol", ha="left", fontsize=14, color=MUTED)

# Escala raíz: la fusión más alta (~175) aplastaría los 4 grupos (< 40) en escala lineal
ax.set_yscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), lambda v: v ** 2))
ax.set_yticks([0, 10, 25, 50, 100, 150, 200])
ax.set_ylabel("Distancia de fusión\n(Ward, escala raíz)")
ax.set_ylim(0, dc_top[1] + 45)
ax.grid(axis="y", color=LINE, linewidth=0.8)
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0)

# Franja: composición de K-Means bajo cada hoja
posiciones = np.arange(5, HOJAS * 10, 10)
for x, hoja in zip(posiciones, R["leaves"]):
    etiquetas = kmeans[miembros(hoja)]
    base = 0.0
    for c in range(4):
        prop = (etiquetas == c).mean()
        if prop > 0:
            franja.bar(x, prop, bottom=base, width=8.4, color=COLORES[c], linewidth=0)
            base += prop
    franja.text(x, -0.08, str(len(etiquetas)), ha="center", va="top", fontsize=11, color=MUTED)
franja.set_ylim(0, 1)
franja.set_yticks([0, 1], ["0 %", "100 %"])
franja.set_ylabel("K-Means", rotation=0, ha="right", va="center")
franja.spines["left"].set_visible(False)
franja.spines["bottom"].set_visible(False)
franja.tick_params(axis="both", length=0)
franja.set_xlim(0, HOJAS * 10)
franja.text(HOJAS * 10, -0.42, "número de lecturas en cada hoja", ha="right", va="top", fontsize=11, color=MUTED)

leyenda = [Patch(color=COLORES[c], label=f"{c} · {NOMBRES[c]}") for c in range(4)]
ax.legend(handles=leyenda, loc="upper right", bbox_to_anchor=(1, 0.8), ncol=2, frameon=False, fontsize=13,
          title="Régimen asignado por K-Means", title_fontsize=13, alignment="right")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("[OK]", OUT)

ari = adjusted_rand_score(kmeans, jerarquico)
tabla = pd.crosstab(kmeans, jerarquico, rownames=["K-Means"], colnames=["Jerárquico"])
coincidencia = tabla.max(axis=1).sum() / n
print(f"Índice de Rand ajustado (K-Means vs jerárquico): {ari:.3f}")
print(f"Coincidencia con el grupo jerárquico mayoritario: {coincidencia:.1%}")
print("Régimen dominante por grupo jerárquico:", {int(k): NOMBRES[v] for k, v in dominante.items()})
print(tabla)
