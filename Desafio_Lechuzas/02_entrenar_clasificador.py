import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Configurar rutas dentro de Desafio_Lechuzas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_ETIQUETADO = os.path.join(BASE_DIR, "10 - lechuzas_etiquetado.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 65)
print(" PASO 2: ENTRENAMIENTO Y SERIALIZACION DEL CLASIFICADOR SOLAR")
print("=" * 65)

if not os.path.exists(CSV_ETIQUETADO):
    raise FileNotFoundError(
        f"No se encontro '{CSV_ETIQUETADO}'. Ejecuta primero 01_clusterizacion_y_eda.py"
    )

# 1. Cargar el dataset ya etiquetado con los clusters descubiertos en el Paso 1
df = pd.read_csv(CSV_ETIQUETADO)

FEATURE_COLS = ["Potencia", "Radiacion", "Temperatura", "Temperatura panel"]
X = df[FEATURE_COLS]
y = df["cluster"]

# 2. Dividir en entrenamiento (80%) y prueba (20%) manteniendo proporcion de clusters
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Escalar las caracteristicas con StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train.values)
X_test_scaled = scaler.transform(X_test.values)

# 4. Entrenar clasificador supervisado Random Forest para produccion
rf_classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
)
rf_classifier.fit(X_train_scaled, y_train)

# 5. Evaluar rendimiento del clasificador sobre el conjunto de prueba
y_pred = rf_classifier.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

print(f"\n=== Reporte de Clasificacion en Produccion (Accuracy: {acc:.4f}) ===")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Cluster 0 (Noche fria)",
            "Cluster 1 (Noche templada y transicion)",
            "Cluster 2 (Generacion media)",
            "Cluster 3 (Generacion pico)",
        ],
    )
)

# 6. Serializar el clasificador y el escalador para FastAPI (main.py)
joblib.dump(rf_classifier, os.path.join(MODELS_DIR, "clasificador_solar_rf.pkl"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler_solar.pkl"))

print("[OK] Clasificador y escalador serializados exitosamente en 'Desafio_Lechuzas/models/'")


# Validacion complementaria por tiempo; no modifica el modelo guardado arriba.
print("\n=== Validacion cronologica (complementaria, no cambia el modelo guardado) ===")
CSV_ORIGINAL = os.path.join(BASE_DIR, "10 - lechuzasdataset.csv")
df_original = pd.read_csv(CSV_ORIGINAL)
if len(df_original) != len(df):
    raise ValueError("Los CSV original y etiquetado tienen distinta cantidad de filas")
if not df_original["Potencia"].reset_index(drop=True).equals(df["Potencia"].reset_index(drop=True)):
    raise ValueError("Potencia no coincide fila a fila entre los CSV original y etiquetado")

ids = df_original["id"]
mask_train = ids < 96 * 731
mask_test = ids >= 96 * 731
if int(mask_test.sum()) != 35_040:
    raise ValueError(f"Se esperaban 35040 filas de prueba; se encontraron {int(mask_test.sum())}")
X_temporal = df[FEATURE_COLS].copy()
X_temporal["Radiacion"] = X_temporal["Radiacion"].clip(lower=0.0)
X_train_t, X_test_t = X_temporal.loc[mask_train], X_temporal.loc[mask_test]
y_train_t, y_test_t = y.loc[mask_train], y.loc[mask_test]
scaler_t = StandardScaler()
X_train_t_scaled = scaler_t.fit_transform(X_train_t.values)
X_test_t_scaled = scaler_t.transform(X_test_t.values)
rf_temporal = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_temporal.fit(X_train_t_scaled, y_train_t)
y_pred_t = rf_temporal.predict(X_test_t_scaled)
acc_t = accuracy_score(y_test_t, y_pred_t)
f1_t = f1_score(y_test_t, y_pred_t, average="macro")
errors_t = int((y_test_t.to_numpy() != y_pred_t).sum())
print(f"Filas train: {len(X_train_t)}")
print(f"Filas test: {len(X_test_t)}")
print(f"Accuracy: {acc_t:.4f}")
print(f"F1 macro: {f1_t:.4f}")
print(f"Errores: {errors_t}")
