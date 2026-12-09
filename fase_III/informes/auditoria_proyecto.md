# Auditoría Inicial del Proyecto — Fase III

**Proyecto:** Recuperación y análisis de pasajes literarios (NLP · Equipo 10)  
**Integrantes:** Juárez Ramírez Roxana Jimena y Reynoso Ortega Valeria  
**Propósito:** Verificar fuentes autoritativas, identificadores, líneas base de Fases I y II, inconsistencias y recursos disponibles antes de ejecutar la Fase III.

---

## 1. Corpus autoritativo e identificadores de documentos

| Archivo | Filas | SHA-256 (prefijo) | Observación |
|---|---:|---|---|
| `datos/literature_raw_corpus.tsv` | 300 | `e94fe3603fb9ba41` | **Corpus autoritativo congelado.** 300 pasajes literarios en español de 33 obras (26 autores canónicos). |
| `datos_Fase_II/originales/literature_raw_corpus.tsv` | 300 | `e94fe3603fb9ba41` | Copia exacta byte a byte del corpus autoritativo. |
| `datos_Fase_II/procesados/documents.tsv` | 300 | `c6de4b5a6d3732a4` | Conserva los 300 `fragment_id` y `text` idénticos, agregando la columna `split` (210 train / 45 dev / 45 test por obra, semilla 0). |
| `datos/literature_normalized_corpus.tsv` | 300 | `b741c1a513e9a15b` | Incluye `text_normalized` (lematizado y sin stopwords de Fase I). **No se usa** para embeddings semánticos ni para BERTopic porque los modelos preentrenados requieren texto natural legible. |

### Verificación de longitud de los pasajes (`text`)
- **Palabras por pasaje:** mínimo = 731, mediana = 1,068, media = 1,074.9, máximo = 1,483.
- **Caracteres por pasaje:** mínimo = 4,299, mediana = 6,161, media = 6,226.1, máximo = 8,708.
- **Implicación técnica crítica:** El 100 % de los pasajes excede la longitud máxima de entrada de modelos compactos de Sentence Transformers (128–512 tokens). En consecuencia, el truncamiento silencioso descartaría más del 60 % de cada pasaje literario; es obligatorio implementar segmentación (*chunking*) por tokens con solapamiento y agregación document-level.

### Correspondencia de IDs entre Fase I, Fase II y Benchmark
- Los 300 identificadores `fragment_id` (`F0001`–`F0302`, con reemplazos documentados de auditoría) son únicos y exactos entre `datos/literature_raw_corpus.tsv`, `vectorizacion/ids_documentos.tsv`, `datos_Fase_II/procesados/documents.tsv` y `benchmark/qrels.tsv`.

---

## 2. Benchmark de recuperación congelado (Fase I)

- `benchmark/queries.tsv` (SHA-256 `946e2eba...`): 15 consultas en español, equilibradas por dificultad:
  - Nivel 1 (fácil): `Q01`–`Q05` (5 consultas)
  - Nivel 2 (media): `Q06`–`Q10` (5 consultas)
  - Nivel 3 (difícil): `Q11`–`Q15` (5 consultas)
- `benchmark/qrels.tsv` (SHA-256 `1b26605f...`): 190 juicios graduados (`relevance` ∈ {1, 2}), entre 12 y 15 pasajes relevantes por consulta (media: 12.67). Documentos ausentes en `qrels.tsv` se tratan como relevancia 0 conforme a `scripts/10_evaluar_benchmark.py`.
- **Definiciones exactas heredadas de Fase I (`scripts/10_evaluar_benchmark.py`):**
  - Relevancia binaria (`> 0`) para `P@10`, `R@10`, `F1@10` y `RR` (truncado al Top-10; `MRR` = media de `RR` sobre las 15 consultas).
  - `F1@10` calculado por consulta antes de promediar.
  - `nDCG@10` con ganancia graduada $2^{\text{rel}} - 1$ y descuento $\log_2(i + 1)$, normalizado contra el ordenamiento ideal Top-10 de `qrels.tsv`.

---

## 3. Línea base léxica de Fase I (inconsistencia detectada y decisión)

Al inspeccionar `resultados/comparacion_configuraciones.tsv` y `resultados/resumen.json` se detectó un matiz relevante:

| Configuración (Fase I) | P@10 | R@10 | F1@10 | nDCG@10 | MRR | Rol |
|---|---:|---:|---:|---:|---:|---|
| `texto_1_frecuencia` | **0.1533** | **0.1180** | **0.1331** | **0.1768** | **0.5178** | **Mejor configuración léxica real de Fase I** (superior en todas las métricas) |
| `texto_1_tfidf` | 0.1400 | 0.1073 | 0.1213 | 0.1497 | 0.3725 | Baseline elegida *a priori* en `resumen.json` |
| `texto_1_binaria` | 0.1333 | 0.1014 | 0.1150 | 0.1215 | 0.2467 | Tercera mejor |

**Decisión metodológica:** La especificación oficial (`04_literary_Stage_III_Final.pdf`, secciones 2 y 6) exige comparar contra **la mejor configuración léxica de Fase I** (*BEST Stage I lexical configuration*). Por lo tanto, la comparación principal en `retrieval_comparison.tsv` utiliza **`texto_1_frecuencia`** (`Stage I best`), documentando además `texto_1_tfidf` como referencia secundaria en el informe y tablas complementarias para total trazabilidad con Fase I.

---

## 4. Resultados de modelado temático de Fase II para comparación

De acuerdo con `documentacion_Fase_II/SELECCION_DEV.md` y `documentacion_Fase_II/seleccion_dev.json`, las configuraciones ganadoras de Fase II fueron:

- **LDA (`T013`):** 2 temas, preprocesamiento `N2` (minúsculas, lematización y eliminación de stopwords), conteos, unigramas, `min_df=3`, `max_df=0.85`, `max_features=5000`, `batch`, `max_iter=30`, semilla 42.
  - Tema 0: `dar | puerta | sentir | parecer | ojo | mano | pensar | volver | mirar | hombre`
  - Tema 1: `señor | querer | día | deber | hombre | dar | bien | casa | parecer | creer`
- **NMF (`T002`):** 4 componentes, preprocesamiento `N0` (tokens crudos con signos y mayúsculas), TF-IDF, unigramas, `min_df=3`, `max_df=0.85`, `max_features=5000`, `nndsvda`, `max_iter=200`, semilla 42.
  - Tema 0: `me | mi | yo | usted | ella | » | ya | mí | cuando | mis`
  - Tema 1: `— | ... | usted | te | dijo | Raskolnikoff | No | Heathcliff | señora | él`
  - Tema 2: `á | Vd. | Silver | ó | — | páramo | me | Holmes | Capitán | sir`
  - Tema 3: `D'Artagnan | -dijo | señor | Athos | os | Milady | cardenal | vos | Porthos | Tréville`

**Nota crítica sobre elegibilidad y preprocesamiento (Sección 9 de la especificación):**
- `T002` (NMF) fue entrenado sobre `N0`, por lo que sus representaciones originales incluyen puntuación (`—`, `...`, `»`), mayúsculas y formas con guion/punto (`-dijo`, `Vd.`).
- `T013` (LDA) fue entrenado sobre `N2` (lematizado), por lo que algunos lemas (como verbos en infinitivo) podrían tener distinto comportamiento o frecuencia en un vocabulario de referencia superficial.
- Conforme a la especificación oficial: **no se modifican las palabras originales de LDA y NMF**; se aplica estrictamente la regla de elegibilidad común (10 palabras distintas válidas presentes en el vocabulario de referencia común del corpus) y se reporta tanto el conteo de temas elegibles como el análisis explícito de diferencias de preprocesamiento.
- Además, `resultados_Fase_II/topic_results.tsv` contiene las 1,800 filas (300 documentos × 2 temas LDA + 300 documentos × 4 temas NMF) cubriendo los 300 pasajes completos (`train`, `dev` y `test`), lo que permite comparar los temas dominantes de cualquier pasaje en el análisis cualitativo.

---

## 5. Inconsistencias menores detectadas en el repositorio heredado

1. `documentacion_Fase_II/CHECKLIST.md` dejó sin marcar los pasos 7–10 aunque los artefactos correspondientes (`resultados_Fase_II/evaluacion_test/`, `scripts_Fase_II/09_recuperacion_fase_ii.py`, `informes_Fase_II/informe_proyecto_faseII.pdf`) sí fueron ejecutados y entregados.
2. `resultados/resumen.json` reporta `estado: "Resultados provisionales sobre benchmark de desarrollo con juicios IA; validación humana pendiente"`. Se conserva esta advertencia metodológica de forma íntegra sin alterar el benchmark congelado.
3. `04_literary_Stage_III_Final.pdf` menciona un notebook de ejemplo del curso (*"supplied notebook"*), el cual no se encuentra dentro del repositorio local; sin embargo, la especificación PDF detalla todos los hiperparámetros exactos (`n_neighbors=15`, `n_components=5`, `min_dist=0.0`, `metric='cosine'`, `seed=42`, HDBSCAN euclídeo con `min_samples=5`, `BT01: min_cluster_size=10`, `BT02: min_cluster_size=20`, regla de elegibilidad de 10 palabras válidas y formato exacto de todos los TSV), por lo que el alcance es 100 % determinista y completo.

---

## 6. Entorno de cómputo y aislamiento

- **Sistema operativo:** Windows 11.
- **CPU:** 16 núcleos lógicos (sin GPU NVIDIA dedicada; ejecución en CPU).
- **Memoria RAM:** 16.38 GB totales.
- **Python:** 3.14.3.
- **Aislamiento de Fase III:** Se crea un entorno virtual dedicado en `fase_III/.venv_faseIII` para no modificar `.venv`, `requirements.txt`, `requirements_Fase_II.txt` ni ningún archivo original de Fases I y II.
