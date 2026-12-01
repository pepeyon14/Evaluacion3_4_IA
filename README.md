# Evaluaciones 3 y 4 — Segmentación fotovoltaica y automatización en producción (Planta Lechuzas)

Análisis de los regímenes operativos de una planta fotovoltaica a partir de `10 - lechuzasdataset.csv` (105.216 lecturas de potencia, radiación, temperatura ambiente y temperatura del panel). Se descubren los regímenes con **K-Means** (aprendizaje no supervisado) y se automatiza su asignación a lecturas nuevas con un **Random Forest** servido por **FastAPI**.

La explicación completa de las decisiones está en [`Desafio_Lechuzas/EXPLICACION_COMPLETA_PROYECTO.md`](Desafio_Lechuzas/EXPLICACION_COMPLETA_PROYECTO.md).

## Entregables según la pauta

| Entregable | Dónde está |
| :--- | :--- |
| **Ev. 3 · Mapa conceptual** (K-Means vs. jerárquico vs. clasificación) | `03_mapa_conceptual_y_presentacion.html` (sección 1), lámina 2 de `04_presentacion_defensa.html`, sección 1 del notebook |
| **Ev. 3 · Algoritmo implementado y explicado** (EDA, preprocesamiento, k, resultados) | `Notebook_Ev3_Segmentacion_Fotovoltaica.ipynb` y `01_clusterizacion_y_eda.py` |
| **Ev. 3 · Automatización en producción** | `02_entrenar_clasificador.py`, `main.py` (API), `clasificar_lote.py` (CSV), `models/`, `comprobar_ejecucion.py` |
| **Ev. 4 · Presentación ejecutiva/técnica** | `04_presentacion_defensa.html` |

Se implementó **un único algoritmo de agrupamiento (K-Means)**. `06_dendrograma_muestra.py` solo dibuja un dendrograma sobre una muestra de 5.000 lecturas para ilustrar el lado jerárquico del mapa conceptual.

## Estructura

```text
Evaluacion3_4_IA/
├── Desafio_Lechuzas/
│   ├── 10 - lechuzasdataset.csv                    Dataset original (105.216 filas × 5 columnas)
│   ├── 11 - IA -Desafío Segmentación ... .pdf      Enunciado y pauta
│   ├── Notebook_Ev3_Segmentacion_Fotovoltaica.ipynb  EDA, K-Means, validación, clasificador y conclusiones (ejecutado)
│   ├── 01_clusterizacion_y_eda.py                  Limpieza, métricas k = 2..6, K-Means k = 4, CSV etiquetado
│   ├── 02_entrenar_clasificador.py                 Random Forest (80/20 estratificado) y serialización
│   ├── main.py                                     API FastAPI: POST /predict y POST /predict/lote
│   ├── clasificar_lote.py                          Clasifica un CSV de lecturas nuevas sin levantar la API
│   ├── 03_mapa_conceptual_y_presentacion.html      Mapa conceptual, resultados y simulación local
│   ├── 04_presentacion_defensa.html                Presentación de la Evaluación 4
│   ├── 05_graficos_presentacion.py                 Genera los gráficos de la presentación
│   ├── 06_dendrograma_muestra.py                   Ilustración del jerárquico sobre una muestra
│   ├── EXPLICACION_COMPLETA_PROYECTO.md            Explicación de decisiones y resultados
│   ├── models/                                     Modelos .pkl entrenados
│   └── graficos/                                   Gráficos del notebook, métricas de k y gráficos de la presentación
├── comprobar_ejecucion.py                          19 comprobaciones automáticas (API, lotes, reglas, reproducibilidad)
├── ejecutar_local.ps1                              Entrenar, levantar la API o comprobar, en Windows
└── requirements.txt                                Versiones exactas usadas para entrenar
```

## Resultados

### Selección de k (105.216 filas escaladas)

| k | Inercia | Silhouette | Davies-Bouldin | Calinski-Harabasz |
| :---: | :---: | :---: | :---: | :---: |
| 2 | 102.651,4 | 0,6910 | 0,4902 | 326.156,8 |
| 3 | 72.264,5 | 0,5794 | 0,8139 | 253.772,4 |
| **4 (elegido)** | **53.214,3** | **0,4345** | **0,8740** | **242.304,7** |
| 5 | 44.616,7 | 0,4117 | 0,9225 | 221.811,7 |
| 6 | 37.498,4 | 0,4247 | 0,9171 | 215.126,4 |

Las tres métricas internas prefieren k = 2, que solo separa lecturas con sol y sin sol. Se eligió k = 4 por resolución operativa: k = 3 junta todas las noches y k = 5 solo divide el pico según la temperatura. La silueta se estimó con una muestra aleatoria de 10.000 filas.

### Regímenes (k = 4)

| Cluster | Régimen | Lecturas | Radiación media | Potencia media | Ambiente | Panel |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | Noche fría / Standby | 43.012 (40,9 %) | 11,5 W/m² | −32,5 W | 6,6 °C | 5,8 °C |
| 1 | Noche templada y transición | 29.999 (28,5 %) | 60,0 W/m² | −163,6 W | 15,0 °C | 15,0 °C |
| 2 | Generación media | 14.492 (13,8 %) | 612,4 W/m² | −1.783,6 W | 21,0 °C | 25,3 °C |
| 3 | Generación pico / Alta temp. panel | 17.713 (16,8 %) | 952,6 W/m² | −2.690,1 W | 32,0 °C | 39,5 °C |

Los clusters 0 y 1 tienen mediana de radiación 0: los separa la temperatura. El `id` resultó ser el tiempo (una lectura cada 15 minutos durante 3 años) y permite contrastarlo: entre las lecturas sin sol, la noche fría es el 98 % en julio y el 21 % en enero, una asociación clara con la estación.

### Clasificador en producción

- Exactitud en prueba (21.044 filas, 20 % estratificado): **99,56 %**; F1 macro 0,9936.
- Solo en las 10.522 filas de prueba que no aparecen en entrenamiento: **99,13 %**.
- Validación cronológica (entrena con los años 1 y 2, prueba con las 35.040 lecturas del año 3): **99,42 %**; F1 macro 0,9915. El modelo guardado sigue siendo el de la división aleatoria.
- La exactitud mide concordancia con las etiquetas de K-Means, no con estados confirmados por operadores.
- Latencia mediana de la API: ≈20 ms por consulta.

## Ejecución en Windows

Desde la carpeta que contiene este README, en PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\ejecutar_local.ps1 -Modo entrenar
```

`-Modo entrenar` ejecuta `01_clusterizacion_y_eda.py` y `02_entrenar_clasificador.py` (genera el CSV etiquetado, que no se versiona) y luego las comprobaciones. Otros modos:

```powershell
.\ejecutar_local.ps1 -Modo api
```

```powershell
.\ejecutar_local.ps1 -Modo comprobar
```

Con la API activa, Swagger queda en http://127.0.0.1:8000/docs. Para clasificar un archivo sin la API:

```powershell
.\.venv\Scripts\python.exe Desafio_Lechuzas\clasificar_lote.py lecturas_nuevas.csv
```

El CSV de entrada necesita las columnas `Potencia`, `Radiacion`, `Temperatura` y `Temperatura panel`; el resultado agrega régimen, confianza, delta térmico y alertas. Si faltan columnas o hay valores vacíos, no numéricos o fuera de rango, el script lo informa y no genera la salida.

### Reglas de alerta de la API

Son reglas heurísticas que marcan lecturas para revisar, no diagnósticos confirmados:

- **Eléctrica:** radiación > 400 W/m² y potencia ≥ 0 W (sol sin generación; 1.048 casos en el histórico).
- **Térmica:** temperatura del panel ≥ 48 °C (el 2,65 % más caliente del histórico) o panel − ambiente ≥ 15 °C (percentil 99).

La condición climática y la fase lunar se aceptan como contexto y se devuelven en la respuesta, pero el modelo no las usa porque el histórico no las contiene.
