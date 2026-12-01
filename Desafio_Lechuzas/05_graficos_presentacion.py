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
NOMBRES = {0: "0 · Noche fría", 1: "1 · Noche templada y transición", 2: "2 · Generación media", 3: "3 · Generación pico"}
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
cortos = ["Noche fría", "Noche templ.", "Media", "Pico"]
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

# 6. Validación temporal: el id es un índice de 15 minutos (96 lecturas por día, 1.096 días)
#    K-Means no usó el tiempo; si los regímenes calzan con la hora y la estación, son físicos.
hora = (crudo["id"] % 96) / 4
dia_anio = (crudo["id"] // 96) % 365
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
por_hora = pd.crosstab(hora.astype(int), df["cluster"], normalize="index")
base = np.zeros(len(por_hora))
for c in range(4):
    ax1.bar(por_hora.index, por_hora[c], bottom=base, width=0.92, color=COLORES[c], label=NOMBRES[c])
    base += por_hora[c].values
ax1.set_xlim(-0.6, 23.6)
ax1.set_ylim(0, 1)
ax1.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax1.set_xlabel("Hora del día, calculada desde id (lectura cada 15 min)")
ax1.set_title("Régimen asignado según la hora")
ax1.grid(False)
ax1.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)

noche = df["Radiacion"].eq(0).values
mes = (dia_anio[noche] // 30.42).clip(upper=11).astype(int)
fria = pd.Series(df["cluster"].values[noche] == 0).groupby(mes.values).mean()
ax2.bar(fria.index, fria.values, color=COLORES[0], width=0.75, label="Noche fría")
ax2.bar(fria.index, 1 - fria.values, bottom=fria.values, color=COLORES[1], width=0.75, label="Noche templada")
ax2.set_xticks(range(12), list("EFMAMJJASOND"))
ax2.set_ylim(0, 1)
ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax2.set_xlabel("Mes (suponiendo inicio el 1 de enero)")
ax2.set_title("Lecturas sin radiación: fría o templada")
ax2.grid(False)
ax2.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
fig.subplots_adjust(wspace=0.16)
guardar(fig, "validacion_temporal.png")

pico_solar = crudo["Radiacion"].groupby(hora).mean().idxmax()
print(f"Hora con mayor radiación media: {pico_solar:.2f} h")
print("Autocorrelación de la radiación a 96 pasos (24 h):",
      round(crudo["Radiacion"].autocorr(96), 3))
print("Proporción de noche fría por mes:", fria.round(2).to_dict())
print("Régimen por hora (00, 06, 12, 18 h):\n", por_hora.loc[[0, 6, 12, 18]].round(2))

print("Lecturas con radiación > 400 y potencia >= 0:", int(anomalia.sum()))
print("Cluster asignado a esas lecturas:", df.loc[anomalia.values, "cluster"].value_counts().sort_index().to_dict())
