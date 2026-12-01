"""Servicio de inferencia: clasifica lecturas nuevas de sensores en un régimen operativo.

Usa el Random Forest y el escalador guardados por 02_entrenar_clasificador.py.
Las mismas reglas se aplican a una lectura (POST /predict) o a un lote (POST /predict/lote);
clasificar_lote.py reutiliza `diagnosticar` para procesar un archivo CSV.
"""
import os
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "clasificador_solar_rf.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler_solar.pkl")
VARIABLES = ["Potencia", "Radiacion", "Temperatura", "Temperatura panel"]
MAX_LOTE = 10_000

app = FastAPI(
    title="API de Segmentación y Monitoreo Fotovoltaico - Planta Lechuzas",
    description=(
        "Clasifica lecturas de Potencia, Radiación, Temperatura ambiente y Temperatura del panel "
        "en uno de los cuatro regímenes descubiertos con K-Means, y aplica reglas de alerta. "
        "La condición climática y la fase lunar son contexto opcional: se devuelven en la respuesta, "
        "pero el modelo no las usa porque el histórico de entrenamiento no las contiene."
    ),
    version="1.1",
)

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    raise RuntimeError(
        f"Error al cargar los modelos desde '{BASE_DIR}/models/'. "
        f"Ejecuta primero 01_clusterizacion_y_eda.py y 02_entrenar_clasificador.py. Detalle: {e}"
    )
# Una sola hebra: para pocas filas, repartir 100 árboles entre hebras cuesta más de lo que ahorra
model.n_jobs = 1

REGIMENES_SOLARES = {
    0: {
        "nombre": "Noche fría / Standby",
        "descripcion": "Sin radiación en la gran mayoría de las lecturas y temperaturas bajas; el inversor está en espera.",
        "accion_recomendada": "Monitoreo pasivo.",
    },
    1: {
        "nombre": "Noche templada y transición",
        "descripcion": "Noches con temperatura moderada y lecturas de radiación baja (amanecer, atardecer o nubosidad).",
        "accion_recomendada": "Operación normal; generación baja o nula esperable.",
    },
    2: {
        "nombre": "Generación media",
        "descripcion": "Radiación moderada-alta con calentamiento moderado del panel.",
        "accion_recomendada": "Inyección estable a la red.",
    },
    3: {
        "nombre": "Generación pico / Alta temp. panel",
        "descripcion": "Máxima radiación y potencia, con el panel varios grados sobre el ambiente.",
        "accion_recomendada": "Vigilar el delta térmico del panel para evitar pérdida de eficiencia por calor.",
    },
}

ALERTA_ELECTRICA = "ALERTA CRÍTICA: Alta radiación sin generación eléctrica (posible falla en inversor/fusible)"
ALERTA_TERMICA = "ALERTA TÉRMICA: Sobrecalentamiento en superficie del panel (pérdida de eficiencia)"
SIN_ALERTA = "Sin anomalías"


def diagnosticar(lecturas: pd.DataFrame) -> pd.DataFrame:
    """Clasifica un DataFrame con las columnas de VARIABLES y agrega régimen, confianza y alertas."""
    faltantes = [c for c in VARIABLES if c not in lecturas.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas: {faltantes}")
    datos = lecturas[VARIABLES].astype(float).copy()
    # Misma limpieza que en el entrenamiento: la radiación negativa es ruido nocturno del sensor
    datos["Radiacion"] = datos["Radiacion"].clip(lower=0.0)

    escaladas = scaler.transform(datos.values)
    probabilidades = model.predict_proba(escaladas)
    clusters = model.classes_[probabilidades.argmax(axis=1)].astype(int)

    delta = (datos["Temperatura panel"] - datos["Temperatura"]).round(2)
    electrica = (datos["Radiacion"] > 400) & (datos["Potencia"] >= 0)
    termica = (datos["Temperatura panel"] >= 48.0) | (delta >= 15.0)
    alerta = np.select([electrica, termica], [ALERTA_ELECTRICA, ALERTA_TERMICA], default=SIN_ALERTA)

    salida = lecturas.copy()
    salida["cluster"] = clusters
    salida["regimen_operativo"] = [REGIMENES_SOLARES[c]["nombre"] for c in clusters]
    salida["confianza_modelo"] = probabilidades.max(axis=1).round(4)
    salida["radiacion_procesada_Wm2"] = datos["Radiacion"].values
    salida["potencia_generada_estimada_W"] = (-datos["Potencia"]).clip(lower=0).round(2).values
    salida["delta_termico_panel_C"] = delta.values
    salida["alerta_operativa"] = alerta
    return salida


class SensorFotovoltaicoInput(BaseModel):
    # Rangos amplios: rechazan valores imposibles sin descartar lecturas reales extremas
    potencia: float = Field(..., alias="Potencia", ge=-10_000, le=1_000, description="Potencia registrada (W); negativo = generación")
    radiacion: float = Field(..., alias="Radiacion", ge=-100, le=2_000, description="Irradiancia solar (W/m²)")
    temperatura: float = Field(..., alias="Temperatura", ge=-40, le=70, description="Temperatura ambiente (°C)")
    temperatura_panel: float = Field(..., alias="Temperatura panel", ge=-40, le=100, description="Temperatura del panel (°C)")
    condicion_climatica: Optional[str] = Field(
        default=None, description="Contexto opcional (no lo usa el modelo): Despejado, Nublado, Lluvia..."
    )
    fase_lunar: Optional[str] = Field(
        default=None, description="Contexto opcional (no lo usa el modelo): Luna Nueva, Luna Llena..."
    )

    model_config = ConfigDict(populate_by_name=True)


def _a_tabla(lecturas: List[SensorFotovoltaicoInput]) -> pd.DataFrame:
    return pd.DataFrame(
        [[l.potencia, l.radiacion, l.temperatura, l.temperatura_panel] for l in lecturas], columns=VARIABLES
    )


def _respuesta(fila: pd.Series, lectura: SensorFotovoltaicoInput) -> dict:
    cluster = int(fila["cluster"])
    return {
        "cluster": cluster,
        "regimen_operativo": fila["regimen_operativo"],
        "confianza_modelo": float(fila["confianza_modelo"]),
        "potencia_generada_estimada_W": float(fila["potencia_generada_estimada_W"]),
        "delta_termico_panel_C": float(fila["delta_termico_panel_C"]),
        "alerta_operativa": fila["alerta_operativa"],
        "recomendacion": REGIMENES_SOLARES[cluster]["accion_recomendada"],
        "contexto_ambiental": {
            "condicion_climatica": lectura.condicion_climatica,
            "fase_lunar": lectura.fase_lunar,
            "radiacion_procesada_Wm2": float(fila["radiacion_procesada_Wm2"]),
            "nota": "El clima y la fase lunar se registran como contexto; no intervienen en la predicción.",
        },
    }


@app.get("/")
def read_root():
    return {
        "status": "active",
        "planta": "Fotovoltaica Lechuzas",
        "message": "API de segmentación y clasificación fotovoltaica activa",
        "endpoints": ["POST /predict", "POST /predict/lote"],
    }


@app.post("/predict")
def predict_regimen_solar(data: SensorFotovoltaicoInput):
    try:
        fila = diagnosticar(_a_tabla([data])).iloc[0]
        return _respuesta(fila, data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/lote")
def predict_lote(lecturas: List[SensorFotovoltaicoInput]):
    if not lecturas:
        raise HTTPException(status_code=422, detail="El lote está vacío")
    if len(lecturas) > MAX_LOTE:
        raise HTTPException(status_code=413, detail=f"Máximo {MAX_LOTE} lecturas por solicitud")
    try:
        tabla = diagnosticar(_a_tabla(lecturas))
        resultados = [_respuesta(fila, l) for (_, fila), l in zip(tabla.iterrows(), lecturas)]
        return {
            "total": len(resultados),
            "por_regimen": {REGIMENES_SOLARES[c]["nombre"]: int((tabla["cluster"] == c).sum()) for c in range(4)},
            "alertas": int((tabla["alerta_operativa"] != SIN_ALERTA).sum()),
            "resultados": resultados,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
