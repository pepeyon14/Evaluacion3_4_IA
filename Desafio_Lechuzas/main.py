"""Servicio de inferencia: clasifica lecturas nuevas de sensores en un regimen operativo.

Usa el Random Forest y el escalador guardados por 02_entrenar_clasificador.py.
Las mismas reglas se aplican a una lectura (POST /predict) o a un lote (POST /predict/lote);
clasificar_lote.py reutiliza `diagnosticar` para procesar un archivo CSV.
"""
import logging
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
RANGOS = {
    "Potencia": (-10000, 1000),
    "Radiacion": (-100, 2000),
    "Temperatura": (-40, 70),
    "Temperatura panel": (-40, 100),
}
logger = logging.getLogger(__name__)

app = FastAPI(
    title="API de Segmentacion y Monitoreo Fotovoltaico - Planta Lechuzas",
    description=(
        "Clasifica lecturas de Potencia, Radiacion, Temperatura ambiente y Temperatura del panel "
        "en uno de los cuatro regimenes descubiertos con K-Means, y aplica reglas de alerta. "
        "La condicion climatica y la fase lunar son contexto opcional: se devuelven en la respuesta, "
        "pero el modelo no las usa porque el historico de entrenamiento no las contiene."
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
# Una sola hebra: para pocas filas, repartir 100 arboles entre hebras cuesta mas de lo que ahorra
model.n_jobs = 1

REGIMENES_SOLARES = {
    0: {
        "nombre": "Noche fria / Standby",
        "descripcion": "Sin radiacion en la gran mayoria de las lecturas y temperaturas bajas; el inversor esta en espera.",
        "accion_recomendada": "Monitoreo pasivo.",
    },
    1: {
        "nombre": "Noche templada y transicion",
        "descripcion": "Noches con temperatura moderada y lecturas de radiacion baja (amanecer, atardecer o nubosidad).",
        "accion_recomendada": "Operacion normal; generacion baja o nula esperable.",
    },
    2: {
        "nombre": "Generacion media",
        "descripcion": "Radiacion moderada-alta con calentamiento moderado del panel.",
        "accion_recomendada": "Inyeccion estable a la red.",
    },
    3: {
        "nombre": "Generacion pico / Alta temp. panel",
        "descripcion": "Maxima radiacion y potencia, con el panel varios grados sobre el ambiente.",
        "accion_recomendada": "Vigilar el delta termico del panel para evitar perdida de eficiencia por calor.",
    },
}

ALERTA_ELECTRICA = "ALERTA CRITICA: Alta radiacion sin generacion electrica (posible falla en inversor/fusible)"
ALERTA_TERMICA = "ALERTA TERMICA: Sobrecalentamiento en superficie del panel (perdida de eficiencia)"
SIN_ALERTA = "Sin anomalias"


def validar_lecturas(df: pd.DataFrame) -> list[str]:
    """Devuelve problemas de columnas y valores en las lecturas recibidas."""
    problemas = []
    faltantes = [columna for columna in VARIABLES if columna not in df.columns]
    if faltantes:
        problemas.append(f"Columnas faltantes: {', '.join(faltantes)}")
    for columna in VARIABLES:
        if columna not in df.columns:
            continue
        valores = pd.to_numeric(df[columna], errors="coerce")
        invalidos = valores.isna() | ~np.isfinite(valores)
        if invalidos.any():
            indices = df.index[invalidos].tolist()[:5]
            problemas.append(
                f"{columna}: {int(invalidos.sum())} filas con valores no numericos, NaN o infinitos; "
                f"indices: {indices}"
            )
            continue
        minimo, maximo = RANGOS[columna]
        fuera = (valores < minimo) | (valores > maximo)
        if fuera.any():
            indices = df.index[fuera].tolist()[:5]
            problemas.append(
                f"{columna}: {int(fuera.sum())} filas fuera de rango [{minimo}, {maximo}]; "
                f"indices: {indices}"
            )
    return problemas


def diagnosticar(lecturas: pd.DataFrame) -> pd.DataFrame:
    """Clasifica un DataFrame con las columnas de VARIABLES y agrega regimen, confianza y alertas."""
    faltantes = [c for c in VARIABLES if c not in lecturas.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas: {faltantes}")
    datos = lecturas[VARIABLES].astype(float).copy()
    # Misma limpieza que en el entrenamiento: la radiacion negativa es ruido nocturno del sensor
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
    potencia: float = Field(
        ..., alias="Potencia", ge=RANGOS["Potencia"][0], le=RANGOS["Potencia"][1],
        description="Potencia registrada (W); negativo = generacion",
    )
    radiacion: float = Field(
        ..., alias="Radiacion", ge=RANGOS["Radiacion"][0], le=RANGOS["Radiacion"][1],
        description="Irradiancia solar (W/m2)",
    )
    temperatura: float = Field(
        ..., alias="Temperatura", ge=RANGOS["Temperatura"][0], le=RANGOS["Temperatura"][1],
        description="Temperatura ambiente (C)",
    )
    temperatura_panel: float = Field(
        ..., alias="Temperatura panel", ge=RANGOS["Temperatura panel"][0], le=RANGOS["Temperatura panel"][1],
        description="Temperatura del panel (C)",
    )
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
            "nota": "El clima y la fase lunar se registran como contexto; no intervienen en la prediccion.",
        },
    }


@app.get("/")
def read_root():
    return {
        "status": "active",
        "planta": "Fotovoltaica Lechuzas",
        "message": "API de segmentacion y clasificacion fotovoltaica activa",
        "endpoints": ["POST /predict", "POST /predict/lote"],
    }


@app.post("/predict")
def predict_regimen_solar(data: SensorFotovoltaicoInput):
    try:
        fila = diagnosticar(_a_tabla([data])).iloc[0]
        return _respuesta(fila, data)
    except Exception:
        logger.exception("Error interno al clasificar la lectura")
        raise HTTPException(status_code=500, detail="Error interno al clasificar la lectura")


@app.post("/predict/lote")
def predict_lote(lecturas: List[SensorFotovoltaicoInput]):
    if not lecturas:
        raise HTTPException(status_code=422, detail="El lote esta vacio")
    if len(lecturas) > MAX_LOTE:
        raise HTTPException(status_code=413, detail=f"Maximo {MAX_LOTE} lecturas por solicitud")
    try:
        tabla = diagnosticar(_a_tabla(lecturas))
        resultados = [_respuesta(fila, l) for (_, fila), l in zip(tabla.iterrows(), lecturas)]
        return {
            "total": len(resultados),
            "por_regimen": {REGIMENES_SOLARES[c]["nombre"]: int((tabla["cluster"] == c).sum()) for c in range(4)},
            "alertas": int((tabla["alerta_operativa"] != SIN_ALERTA).sum()),
            "resultados": resultados,
        }
    except Exception:
        logger.exception("Error interno al clasificar la lectura")
        raise HTTPException(status_code=500, detail="Error interno al clasificar la lectura")
