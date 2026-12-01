"""Genera los gráficos de 04_presentacion_defensa.html con la paleta de la presentación.

Requiere haber ejecutado 01_clusterizacion_y_eda.py y 02_entrenar_clasificador.py.
Las imágenes quedan en graficos/presentacion/.
"""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "graficos", "presentacion")
os.makedirs(OUT_DIR, exist_ok=True)

INK, MUTED, LINE = "#142c29", "#4a625e", "#d5ded5"
GREEN, DARK, LIME = "#075848", "#10362f", "#d9f279"
ALERT = "#c8553d"
COLORES = {0: "#10362f", 1: "#6fa596", 2: "#e0a93c", 3: "#c8553d"}
NOMBRES = {0: "0 · Nocturno", 1: "1 · Baja radiación", 2: "2 · Generación media", 3: "3 · Generación pico"}
VARIABLES = ["Potencia", "Radiacion", "Temperatura", "Temperatura panel"]
ETIQUETAS = {"Potencia": "Potencia (W)", "Radiacion": "Radiación (W/m²)",
             "Temperatura": "Ambiente (°C)", "Temperatura panel": "Panel (°C)"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": LINE,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
})


def guardar(fig, nombre):
    fig.savefig(os.path.join(OUT_DIR, nombre), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[OK]", nombre)


crudo = pd.read_csv(os.path.join(BASE_DIR, "10 - lechuzasdataset.csv"))
crudo.columns = crudo.columns.str.strip()
df = pd.read_csv(os.path.join(BASE_DIR, "10 - lechuzas_etiquetado.csv"))
muestra = df.sample(20000, random_state=42)

# 1. Distribución de las variables originales
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for ax, col in zip(axes, VARIABLES):
    ax.hist(crudo[col], bins=50, color=GREEN, edgecolor="white", linewidth=0.3)
    ax.set_title(ETIQUETAS[col])
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f} mil"))
axes[0].set_ylabel("Registros")
fig.tight_layout()
guardar(fig, "eda_histogramas.png")

# 2. Correlación entre sensores
corr = crudo[VARIABLES].corr()
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("lechuzas", [ALERT, "#f4f5ee", GREEN])
fig, ax = plt.subplots(figsize=(4.2, 3.4))
ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
cortas = ["Potencia", "Radiación", "Ambiente", "Panel"]
ax.set_xticks(range(4), cortas)
ax.set_yticks(range(4), cortas)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
for i in range(4):
    for j in range(4):
        v = corr.iloc[i, j]
        ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center",
                fontweight="bold", color="white" if abs(v) > 0.6 else INK)
fig.tight_layout()
guardar(fig, "eda_correlacion.png")

# 3. Regímenes en el plano radiación–potencia y diferencia térmica
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
for c in range(4):
    s = muestra[muestra["cluster"] == c]
    ax1.scatter(s["Radiacion"], s["Potencia"], s=3, alpha=0.45, color=COLORES[c], label=NOMBRES[c], rasterized=True)
    ax2.scatter(s["Radiacion"], s["Temperatura panel"] - s["Temperatura"], s=3, alpha=0.45, color=COLORES[c], rasterized=True)
ax1.set_xlabel("Radiación (W/m²)")
ax1.set_ylabel("Potencia (W)")
ax1.set_title("Radiación vs. potencia")
ax1.legend(markerscale=5, frameon=False, loc="lower left", fontsize=10)
ax2.set_xlabel("Radiación (W/m²)")
ax2.set_ylabel("Panel − ambiente (°C)")
ax2.set_title("Diferencia térmica del panel")
fig.tight_layout()
guardar(fig, "regimenes_dispersion.png")

# 4. Matriz de confusión del Random Forest (mismo split que el entrenamiento)
X, y = df[VARIABLES], df["cluster"]
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler_solar.pkl"))
rf = joblib.load(os.path.join(BASE_DIR, "models", "clasificador_solar_rf.pkl"))
cm = confusion_matrix(y_test, rf.predict(scaler.transform(X_test.values)))
fondo = matplotlib.colors.LinearSegmentedColormap.from_list("verde", ["#f4f5ee", "#e6edd9", GREEN])
fig, ax = plt.subplots(figsize=(5.6, 4.8))
ax.imshow(np.log1p(cm), cmap=fondo)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
cortos = ["Nocturno", "Baja rad.", "Media", "Pico"]
ax.set_xticks(range(4), cortos)
ax.set_yticks(range(4), cortos)
ax.set_xlabel("Predicción del Random Forest")
ax.set_ylabel("Etiqueta de K-Means")
for i in range(4):
    for j in range(4):
        v = cm[i, j]
        destacado = (i, j) in [(2, 3), (3, 2)]
        ax.text(j, i, f"{v:,}".replace(",", "."), ha="center", va="center",
                fontweight="bold", fontsize=12 if i == j else 11,
                color="white" if i == j else (ALERT if destacado else MUTED))
ax.set_title(f"{int(np.trace(cm)):,} aciertos · {int(cm.sum() - np.trace(cm))} errores".replace(",", "."))
fig.tight_layout()
guardar(fig, "matriz_confusion.png")

# 5. Hallazgo: radiación alta sin generación (regla de alerta eléctrica)
rad = crudo["Radiacion"].clip(lower=0)
anomalia = (rad > 400) & (crudo["Potencia"] >= 0)
m = crudo.assign(rad=rad, anomalia=anomalia).sample(20000, random_state=42)
fig, ax = plt.subplots(figsize=(8.2, 4.4))
normal = m[~m["anomalia"]]
raras = crudo.assign(rad=rad)[anomalia]
ax.scatter(normal["rad"], normal["Potencia"], s=3, alpha=0.3, color="#9fbab2", label="Lecturas", rasterized=True)
ax.scatter(raras["rad"], raras["Potencia"], s=10, alpha=0.8, color=ALERT,
           label=f"Radiación > 400 W/m² y potencia ≥ 0 W ({anomalia.sum():,} lecturas)".replace(",", "."), rasterized=True)
ax.axvline(400, color=ALERT, linestyle="--", linewidth=1)
ax.set_xlabel("Radiación (W/m²)")
ax.set_ylabel("Potencia (W)")
ax.set_title("Sol sin generación eléctrica")
ax.legend(markerscale=2, frameon=False, loc="lower left", fontsize=10)
fig.tight_layout()
guardar(fig, "hallazgo_sin_generacion.png")

print("Lecturas con radiación > 400 y potencia >= 0:", int(anomalia.sum()))
print("Cluster asignado a esas lecturas:", df.loc[anomalia.values, "cluster"].value_counts().sort_index().to_dict())
