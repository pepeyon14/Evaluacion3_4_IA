"""Comprobacion HTTP y reproduccion de resultados; no modifica los modelos."""
import atexit
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
APP_DIR = BASE / "Desafio_Lechuzas"
LOCAL_SERVER = "--local-server" in sys.argv
PORT = globals().get("TEST_PORT", 8001 if LOCAL_SERVER else 8000)
URL = f"http://127.0.0.1:{PORT}"
results = []

if LOCAL_SERVER:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config("Desafio_Lechuzas.main:app", host="127.0.0.1",
                                          port=PORT, http="h11", ws="none", log_level="warning"))
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    def stop_server():
        server.should_exit = True
        server_thread.join(timeout=5)

    atexit.register(stop_server)
    deadline = time.monotonic() + 20
    while not server.started and server_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("No se pudo iniciar el servidor de prueba")


def request(method, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(URL + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            status, body = response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        status, body = error.code, error.read().decode("utf-8")
    try:
        return status, json.loads(body)
    except json.JSONDecodeError:
        return status, body


def check(name, condition, evidence):
    results.append({"prueba": name, "correcta": bool(condition), "evidencia": evidence})
    print(("OK " if condition else "FALLO ") + name)


status, body = request("GET", "/")
check("Estado de la API", status == 200 and body.get("status") == "active", {"status": status, "body": body})
status, body = request("GET", "/docs")
check("Documentacion Swagger", status == 200 and "swagger" in body.lower(), {"status": status})
status, body = request("GET", "/openapi.json")
check("Esquema OpenAPI", status == 200 and "/predict" in body.get("paths", {}), {"status": status})

cases = [
    ("Lectura nocturna propuesta en el HTML", [8, -5, 17, 15]),
    ("Lectura de baja radiacion", [-641, 142, 14, 12]),
    ("Lectura de generacion media", [-1852, 511, 22, 25]),
    ("Lectura de generacion alta", [-2897, 946, 25, 37]),
    ("Regla de alerta electrica", [5, 850, 28, 49]),
    ("Regla de alerta termica", [-2500, 900, 28, 49]),
]
columns = ["Potencia", "Radiacion", "Temperatura", "Temperatura panel"]
for name, values in cases:
    status, body = request("POST", "/predict", dict(zip(columns, values)))
    valid = status == 200 and body.get("cluster") in range(4) and 0 <= body.get("confianza_modelo", -1) <= 1
    if "electrica" in name:
        valid = valid and "CRITICA" in body.get("alerta_operativa", "")
    if "termica" in name:
        valid = valid and "TERMICA" in body.get("alerta_operativa", "")
    check(name, valid, {"status": status, "body": body})

night = dict(zip(columns, [8, -5, 17, 15]))
_, negative = request("POST", "/predict", night)
_, zero = request("POST", "/predict", {**night, "Radiacion": 0})
check("Radiacion negativa procesada como cero", negative == zero, {"negativa": negative, "cero": zero})
_, context = request("POST", "/predict", {**night, "condicion_climatica": "Lluvia", "fase_lunar": "Luna Nueva"})
check("Clima y fase lunar son contexto, no predictores", negative["cluster"] == context["cluster"] and negative["confianza_modelo"] == context["confianza_modelo"], {"base": negative, "contexto_modificado": context})
for name, payload in [("Rechazo de campos faltantes", {}), ("Rechazo de dato no numerico", {**night, "Potencia": "abc"}),
                      ("Rechazo de valor fisicamente imposible", {**night, "Radiacion": 50000})]:
    status, body = request("POST", "/predict", payload)
    check(name, status == 422, {"status": status, "body": body})

lote = [dict(zip(columns, values)) for _, values in cases]
status, body = request("POST", "/predict/lote", lote)
individuales = [request("POST", "/predict", lectura)[1]["cluster"] for lectura in lote]
check("Lote clasifica igual que lecturas individuales",
      status == 200 and body.get("total") == len(lote) and [r["cluster"] for r in body["resultados"]] == individuales,
      {"status": status, "total": body.get("total") if isinstance(body, dict) else None,
       "por_regimen": body.get("por_regimen") if isinstance(body, dict) else None})
status, body = request("POST", "/predict/lote", [])
check("Rechazo de lote vacio", status == 422, {"status": status})

tiempos = []
for _ in range(20):
    inicio = time.perf_counter()
    request("POST", "/predict", dict(zip(columns, cases[2][1])))
    tiempos.append((time.perf_counter() - inicio) * 1000)
latencia = float(np.median(tiempos))
check("Latencia mediana por consulta HTTP menor a 200 ms", latencia < 200, {"mediana_ms": round(latencia, 1)})

df = pd.read_csv(APP_DIR / "10 - lechuzas_etiquetado.csv")
X, y = df[columns], df["cluster"]
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = joblib.load(APP_DIR / "models/scaler_solar.pkl")
classifier = joblib.load(APP_DIR / "models/clasificador_solar_rf.pkl")
prediction = classifier.predict(scaler.transform(X_test.values))
accuracy = float(accuracy_score(y_test, prediction))
check("Reproduccion de accuracy publicada", round(accuracy, 4) == 0.9956,
      {"accuracy": accuracy, "test": len(y_test), "aciertos": int((prediction == y_test.values).sum())})

kmeans_scaler = joblib.load(APP_DIR / "models/scaler_kmeans.pkl")
kmeans = joblib.load(APP_DIR / "models/kmeans_solar.pkl")
labels = kmeans.predict(kmeans_scaler.transform(X.values))
scaler_findings = {"diferencias_con_etiquetas_guardadas": int((labels != y.values).sum())}
check("K-Means reproduce todas sus etiquetas con su escalador", np.array_equal(labels, y.values), scaler_findings)
output = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "url": URL,
          "transporte": "HTTP por TCP",
          "filas": len(df), "pruebas": results,
          "hallazgo_escalador": scaler_findings,
          "total": len(results), "correctas": sum(r["correcta"] for r in results)}
destination = APP_DIR / "comprobacion_ejecucion.json"
destination.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"correctas": output["correctas"], "total": output["total"],
                  "accuracy": accuracy, "hallazgo_escalador": scaler_findings}, ensure_ascii=False))
raise SystemExit(0 if output["correctas"] == output["total"] else 1)
