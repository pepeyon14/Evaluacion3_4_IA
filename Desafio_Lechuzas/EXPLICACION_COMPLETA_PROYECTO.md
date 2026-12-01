# Explicación del proyecto — Evaluaciones 3 y 4 (Planta Solar Lechuzas)

Este documento explica qué se hizo, por qué se tomó cada decisión y qué resultados entregó el código sobre las 105.216 filas de `10 - lechuzasdataset.csv`. Todas las cifras se pueden reproducir con los scripts y el notebook del repositorio.

---

## 1. Problema

El dataset tiene 105.216 lecturas de sensores con cinco columnas:

| Columna | Rango observado | Lectura |
| :--- | :--- | :--- |
| `id` | 0 a 105.215 | Índice temporal: una lectura cada 15 minutos durante 3 años (sección 4.1) |
| `Potencia` | −3.133 a 11 W | Negativo = energía generada; positivo pequeño = consumo en espera |
| `Radiacion` | −10 a 1.321 W/m² | Los negativos son ruido nocturno del sensor |
| `Temperatura` | −6 a 48 °C | Temperatura ambiente |
| `Temperatura panel` | −8 a 61 °C | Temperatura de la superficie del panel |

No hay columna de estado: no se sabe cuántos regímenes operativos existen ni a cuál pertenece cada lectura. Por eso el trabajo tiene dos fases:

1. **Descubrir y etiquetar** (no supervisado): K-Means agrupa las lecturas y cada fila recibe un número de régimen (`01_clusterizacion_y_eda.py`).
2. **Automatizar** (supervisado): un Random Forest aprende esas etiquetas y clasifica lecturas nuevas desde una API (`02_entrenar_clasificador.py`, `main.py`).

---

## 2. Qué archivo responde a cada entregable

| Entregable de la pauta | Archivos |
| :--- | :--- |
| **Ev. 3 · Mapa conceptual** | `03_mapa_conceptual_y_presentacion.html` (sección 1), lámina 2 de `04_presentacion_defensa.html`, sección 1 del notebook |
| **Ev. 3 · Algoritmo implementado y explicado** | `Notebook_Ev3_Segmentacion_Fotovoltaica.ipynb`, `01_clusterizacion_y_eda.py`, `graficos/metricas_evaluacion_k.csv` |
| **Ev. 3 · Automatización en producción** | `02_entrenar_clasificador.py`, `main.py`, `clasificar_lote.py`, `models/*.pkl`, `comprobar_ejecucion.py` |
| **Ev. 4 · Presentación** | `04_presentacion_defensa.html` (gráficos generados por `05_graficos_presentacion.py`) |
| **Ev. 4 · Interrogación** | Este documento y las notas del presentador de `04_presentacion_defensa.html` (botón *Notas*) |

El CSV etiquetado (`10 - lechuzas_etiquetado.csv`) no se versiona: lo genera `01_clusterizacion_y_eda.py`.

---

## 3. Mapa conceptual: K-Means, jerárquico y clasificación

| Criterio | K-Means (particional) | Jerárquico aglomerativo (dendrograma) | Random Forest (clasificación) |
| :--- | :--- | :--- | :--- |
| Etiquetas | No las necesita | No las necesita | Las necesita: usa los clusters de K-Means como `y` |
| Principio | Minimiza la inercia $WCSS = \sum_k \sum_{x_i \in C_k} \lVert x_i - \mu_k \rVert^2$ | Une los grupos más cercanos según un criterio de enlace (Ward minimiza el aumento de varianza) | Muchos árboles de decisión que dividen por impureza de Gini y votan |
| Costo con 105.216 filas | ~0,4 s por ajuste | Matriz de distancias de 105.216² × 8 bytes ≈ 88 GB: inviable sin muestrear | ≈20 ms por consulta HTTP |
| Ventajas | Escala bien; los centroides se leen en unidades físicas | No exige fijar k antes; muestra la jerarquía completa | Aprende fronteras no lineales; entrega la proporción de votos por clase |
| Desventajas | Hay que fijar k y escalar; supone grupos compactos | No escala y no tiene `predict()` para datos nuevos | Su calidad depende de las etiquetas que recibe |
| Métricas | Inercia (codo), Silhouette, Davies-Bouldin, Calinski-Harabasz | Corte del dendrograma, distancia cofenética, Silhouette | Exactitud, precisión, recall, F1, matriz de confusión |

**Un solo algoritmo implementado.** La pauta pide implementar un único algoritmo: es K-Means. `06_dendrograma_muestra.py` no forma parte de la solución; solo dibuja un dendrograma sobre 5.000 lecturas para mostrar en la práctica lo que dice el mapa conceptual. Su primera división separa lecturas con sol y sin sol, y al cortarlo en 4 grupos coincide en 88,6 % con K-Means.

---

## 4. Preprocesamiento y selección de k

### 4.1 Hallazgos del análisis exploratorio

- **Sin valores nulos.**
- **Radiación negativa:** 45.142 lecturas entre −1 y −10 W/m². Es el desfase térmico nocturno del piranómetro; la irradiancia no puede ser negativa.
- **Correlaciones:** radiación–potencia −0,96 (más sol, potencia más negativa: el signo negativo es generación) y temperatura ambiente–panel 0,97 (información parcialmente redundante).
- **Filas repetidas:** sin `id`, 49.971 filas (47,5 %) repiten exactamente otra lectura, porque la planta pasa horas en el mismo estado. No se eliminan: cada fila es un instante distinto. Sí se consideran al validar el clasificador.
- **El `id` es el tiempo:** 105.216 = 96 × 1.096, es decir, una lectura cada 15 minutos durante 3 años. La radiación tiene un ciclo de 96 filas (autocorrelación 0,87 a 24 h y −0,48 a 12 h) y la temperatura media diaria un ciclo anual (autocorrelación 0,81 a 365 días).

### 4.2 Decisiones

1. **`id` fuera de las variables.** Es tiempo, no una medición física: si entrara en la distancia, K-Means agruparía por fecha. Se usa después para validar los regímenes.
2. **Radiación negativa a 0 W/m²** con `clip(lower=0)`. Las filas se conservan.
3. **Potencia con su signo.** El negativo es generación y el positivo (hasta 11 W) es consumo en espera.
4. **`StandardScaler`.** K-Means usa distancia euclidiana; sin escalar, la potencia (miles de W) dominaría a las temperaturas (decenas de °C).

### 4.3 Métricas para k = 2..6 (`graficos/metricas_evaluacion_k.csv`)

| k | Inercia | Silhouette | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Qué agrupa |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 2 | 102.651,4 | 0,6910 | 0,4902 | 326.156,8 | Con sol y sin sol |
| 3 | 72.264,5 | 0,5794 | 0,8139 | 253.772,4 | Generación media, pico y un solo bloque de 68.887 lecturas con todas las noches y transiciones |
| **4** | **53.214,3** | **0,4345** | **0,8740** | **242.304,7** | Divide ese bloque en noche fría y noche templada y transición |
| 5 | 44.616,7 | 0,4117 | 0,9225 | 221.811,7 | Divide el pico en dos: ≈885 W/m² con 25 °C y ≈954 W/m² con 35 °C |
| 6 | 37.498,4 | 0,4247 | 0,9171 | 215.126,4 | Subdivisiones adicionales |

**Decisión.** Las tres métricas internas prefieren k = 2, y eso se declara. Se eligió k = 4 por resolución operativa: separa dos estados nocturnos que responden a la estación y dos niveles de generación. De k = 3 a k = 4 la inercia baja 26,4 %; de k = 4 a k = 5, 16,2 %, y k = 5 no agrega un estado operativo nuevo. La silueta se estimó con una muestra aleatoria de 10.000 filas (calcularla completa es O(N²)).

### 4.4 Los cuatro regímenes

| Cluster | Régimen | Lecturas | Radiación media | Potencia media | Ambiente | Panel | Sin radiación |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Noche fría / Standby | 43.012 (40,9 %) | 11,5 W/m² | −32,5 W | 6,6 °C | 5,8 °C | 82 % |
| 1 | Noche templada y transición | 29.999 (28,5 %) | 60,0 W/m² | −163,6 W | 15,0 °C | 15,0 °C | 56 % |
| 2 | Generación media | 14.492 (13,8 %) | 612,4 W/m² | −1.783,6 W | 21,0 °C | 25,3 °C | 0 % |
| 3 | Generación pico / Alta temp. panel | 17.713 (16,8 %) | 952,6 W/m² | −2.690,1 W | 32,0 °C | 39,5 °C | 0 % |

- **Noche fría:** sin sol en la gran mayoría de lecturas y con aire frío; el panel queda incluso más frío que el aire.
- **Noche templada y transición:** más de la mitad de sus lecturas no tiene radiación, pero el aire está a 15 °C; el resto son amaneceres, atardeceres o nubosidad. **Lo que separa los clusters 0 y 1 es la temperatura, no el sol.**
- **Generación media:** el panel solo 4,3 °C sobre el ambiente.
- **Generación pico:** máxima generación, con el panel 7,5 °C sobre el ambiente.

### 4.5 Validación con el tiempo

K-Means no usó el `id`. Reconstruyendo la hora como `(id % 96) / 4` y el mes desde `(id // 96) % 365` (suponiendo inicio el 1 de enero a las 00:00):

- La radiación media es máxima a las **13:30**, coherente con el mediodía solar en Chile con horario de verano.
- De madrugada solo aparecen los dos regímenes nocturnos; la generación pico se concentra entre las 10:00 y las 18:00.
- Entre las lecturas sin sol, la noche fría es el **98 % en julio** y el **21 % en enero**: los clusters 0 y 1 se asocian con el invierno y el verano del hemisferio sur.

Que los regímenes calcen con información que el algoritmo nunca vio respalda que corresponden a estados físicos y no a un artefacto de K-Means. Es una asociación observada bajo el calendario supuesto, no una confirmación de operadores. El gráfico está en `graficos/presentacion/validacion_temporal.png` y en la sección 5.2 del notebook.

---

## 5. Automatización en producción

### 5.1 Entrenamiento del clasificador (`02_entrenar_clasificador.py`)

1. Variables `X`: potencia, radiación, temperatura y temperatura del panel. Objetivo `y`: el cluster de K-Means.
2. División 80/20 estratificada con semilla 42: 84.172 filas de entrenamiento y 21.044 de prueba.
3. `StandardScaler` ajustado solo con entrenamiento y `RandomForestClassifier(n_estimators=100, random_state=42)`.
4. Resultado en prueba: **99,56 %** de exactitud (20.952 aciertos, 92 errores) y F1 macro 0,9936. De los errores, 49 son confusiones entre generación media y pico, regímenes vecinos.
5. Como casi la mitad de las filas se repite, 10.522 filas de prueba son idénticas a alguna de entrenamiento. **Sin ellas, la exactitud es 99,13 %.**
6. **Validación cronológica.** Como el `id` es el tiempo, el script también entrena un modelo aparte con los años 1 y 2 (70.176 lecturas) y lo prueba con el año 3 completo (35.040 lecturas posteriores): **99,42 %** de exactitud, F1 macro 0,9915 y 202 errores. Así se descarta que el resultado dependa de mezclar lecturas vecinas en el tiempo entre entrenamiento y prueba. Ese modelo no se guarda.
7. Se guardan `clasificador_solar_rf.pkl` y `scaler_solar.pkl`. K-Means guarda su propio escalador (`scaler_kmeans.pkl`).

**Alcance de la exactitud.** Mide la concordancia con las etiquetas de K-Means sobre el mismo histórico, no con estados confirmados por operadores. La prueba con el año 3 muestra que el clasificador generaliza a un periodo posterior, aunque las etiquetas de K-Means se obtuvieron con los tres años. Validar contra la operación real requiere contrastar con eventos confirmados.

**Por qué un clasificador y no solo `kmeans.predict`.** La pauta pide automatizar un algoritmo de clasificación. Además, el Random Forest entrega la proporción de árboles que vota por cada régimen, que sirve para detectar lecturas ambiguas (por ejemplo, la lectura de falla eléctrica obtiene 0,51).

### 5.2 Servicio de inferencia (`main.py`)

Toda la lógica vive en la función `diagnosticar`, que usan tres entradas:

| Entrada | Uso |
| :--- | :--- |
| `POST /predict` | Una lectura en JSON |
| `POST /predict/lote` | Hasta 10.000 lecturas en una lista JSON; devuelve además el conteo por régimen y de alertas |
| `clasificar_lote.py` | Un archivo CSV, sin levantar la API |

En cada lectura, `diagnosticar`:

1. Lleva la radiación negativa a 0, igual que en el entrenamiento.
2. Escala con `scaler_solar.pkl` y predice el régimen y su confianza.
3. Calcula la potencia generada (magnitud de la potencia negativa) y el delta térmico (panel − ambiente).
4. Aplica dos reglas de alerta. Son heurísticas: marcan lecturas para revisar, no confirman una falla.
   - **Eléctrica:** radiación > 400 W/m² y potencia ≥ 0 W. Detecta sol sin generación: hay 1.048 casos en el histórico y ningún régimen los aísla (K-Means los reparte entre los clusters 1, 2 y 3), por eso se usa una regla explícita.
   - **Térmica:** panel ≥ 48 °C (el 2,65 % más caliente del histórico) o delta ≥ 15 °C (percentil 99).

La validación de entrada rechaza campos faltantes, datos no numéricos y valores físicamente imposibles (por ejemplo, radiación de 50.000 W/m²); `clasificar_lote.py` aplica los mismos rangos al CSV e indica las filas con problemas. Si ocurre un error interno, la API responde con un mensaje genérico y deja el detalle en el registro del servidor. La condición climática y la fase lunar se aceptan como contexto y se devuelven en la respuesta, pero el modelo no las usa: el histórico no las contiene. Como el `id` permite reconstruir la fecha y la hora, esos datos podrían cruzarse en una versión futura.

### 5.3 Comprobación automática (`comprobar_ejecucion.py`)

19 comprobaciones sobre un servidor de prueba: estado de la API, Swagger, esquema OpenAPI, cuatro lecturas típicas, las dos reglas de alerta, la radiación negativa, el contexto que no afecta la predicción, tres tipos de entrada inválida, el lote frente a lecturas individuales, el lote vacío, la latencia, la exactitud publicada y la reproducción exacta de las etiquetas de K-Means. Se ejecuta con `.\ejecutar_local.ps1 -Modo comprobar`.

---

## 6. Preguntas probables y respuestas

1. **¿Por qué K-Means y no el jerárquico?** La pauta pide un solo algoritmo y el jerárquico no es viable con 105.216 filas (≈88 GB de matriz de distancias) ni tiene `predict()` para lecturas nuevas. K-Means ajusta en ~0,4 s y sus centroides se interpretan físicamente.
2. **Si la silueta es mejor con k = 2, ¿por qué k = 4?** Porque k = 2 solo separa día y noche. Con k = 4 aparecen dos noches que dependen de la estación y dos niveles de generación; k = 5 solo parte el pico por temperatura. Se acepta una separación estadística menor a cambio de resolución operativa, y se declara.
3. **¿Qué diferencia a los clusters 0 y 1 si ambos tienen mediana de radiación 0?** La temperatura: 6,6 °C frente a 15 °C. La validación temporal muestra que es la estación del año.
4. **¿Por qué se corrige la radiación negativa y no la potencia negativa?** La irradiancia no puede ser negativa; esos valores son ruido nocturno. En la potencia el signo tiene significado: negativo acompaña a la radiación alta (correlación −0,96), es generación.
5. **¿El 99,56 % significa que el sistema acierta el estado real de la planta?** No. Mide concordancia con las etiquetas de K-Means. Sin las filas repetidas entre entrenamiento y prueba es 99,13 %, y entrenando con los años 1–2 y probando con el año 3 es 99,42 %.
6. **¿Cómo entra una lectura nueva al sistema?** Por `POST /predict`, por lotes en `POST /predict/lote` o como archivo con `clasificar_lote.py`. Las tres usan la misma limpieza, escalador, modelo y reglas.
7. **¿Usan clima o fase lunar?** No como predictores, porque el histórico no los trae. La API los registra como contexto, y con la fecha reconstruida desde `id` se podrían agregar.
8. **Radiación y potencia están muy correlacionadas (−0,96), igual que temperatura ambiente y panel (0,97). ¿No pesan doble en K-Means?** En parte sí: el escalado iguala unidades, no elimina redundancia, y por eso la agrupación da más peso a los ejes de sol y de calor. Se mantienen las cuatro porque la diferencia entre ellas es justo lo que interesa: potencia que no acompaña a la radiación (sol sin generación) y panel que se aleja del ambiente (delta térmico). Quitar una variable de cada par ocultaría esos casos.
9. **¿De dónde salen los umbrales de alerta?** De la distribución del histórico: 48 °C deja fuera al 2,65 % más caliente y un delta de 15 °C es el percentil 99; 400 W/m² es radiación claramente diurna, donde potencia ≥ 0 no tiene explicación normal. Son reglas para priorizar revisiones; su tasa de falsas alarmas solo se puede medir con eventos confirmados por la planta.
10. **¿Y con datos futuros?** Entrenando con los dos primeros años y probando con el tercero, la exactitud es 99,42 % (F1 macro 0,9915).
