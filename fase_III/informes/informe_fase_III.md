# Informe Técnico · Fase III: Recuperación Semántica y Modelado Temático con BERTopic

**Institución:** Instituto Politécnico Nacional · Escuela Superior de Cómputo (ESCOM)  
**Asignatura:** Procesamiento de Lenguaje Natural · Grupo 6AM1  
**Proyecto:** 04 — Recuperación de pasajes literarios (Etapa III · Final)  
**Equipo 10:** Juárez Ramírez Roxana Jimena y Reynoso Ortega Valeria  
**Fecha:** 9 de diciembre de 2026  

---

## 1. Introducción y objetivos

El presente informe documenta el diseño, implementación, ejecución y evaluación empírica de la **Fase III** del proyecto de Procesamiento de Lenguaje Natural dedicado a la recuperación y análisis temático de pasajes literarios en español. En concordancia con la especificación oficial (*04_literary_Stage_III_Final.pdf*), la Fase III incorpora dos componentes obligatorios basados en representaciones semánticas densas y los compara de manera justa contra las mejores líneas base léxicas de las etapas previas:

1. **Tarea A — Recuperación de información semántica:** representar los 300 pasajes literarios y las 15 consultas del benchmark congelado mediante un único modelo preentrenado de embeddings textuales (sin ajuste fino), recuperar el Top-10 por similitud coseno y contrastar su desempeño contra la mejor configuración léxica de Fase I (`texto_1_frecuencia`, con `texto_1_tfidf` como referencia secundaria).
2. **Tarea B — Modelado temático semántico con BERTopic:** reutilizar exactamente los mismos embeddings de la Tarea A para descubrir temas literarios mediante UMAP, HDBSCAN y c-TF-IDF en dos configuraciones controladas (`BT01` y `BT02`), evaluando su coherencia, diversidad, tasa de valores atípicos (*outliers*) e interpretabilidad frente a las configuraciones seleccionadas en Fase II (`LDA T013` y `NMF T002`).
3. **Integración y reproducibilidad:** exponer ambas capacidades en una interfaz de línea de comandos (CLI) integrada, junto con todos los archivos TSV exigidos, visualizaciones académicas y entorno reproducible aislado en `fase_III/`.

---

## 2. Relación con las Fases I y II

La trazabilidad metodológica se preservó íntegramente sin modificar, renombrar ni sobrescribir archivos originales de las etapas anteriores:

- **Corpus congelado (Fase I → II → III):** `datos/literature_raw_corpus.tsv` (SHA-256 `e94fe3603fb9ba41...`), compuesto por **300 pasajes literarios en español** provenientes de **33 obras** y **26 autores canónicos**. Sus identificadores `fragment_id` son únicos e idénticos en `vectorizacion/ids_documentos.tsv` (Fase I) y `datos_Fase_II/procesados/documents.tsv` (Fase II).
- **Benchmark congelado (Fase I):** `benchmark/queries.tsv` (15 consultas: 5 de nivel 1 fácil, 5 de nivel 2 media y 5 de nivel 3 difícil) y `benchmark/qrels.tsv` (190 juicios graduados con relevancia ∈ {1, 2}, entre 12 y 15 relevantes por consulta). Como se documentó en Fase I (`resultados/resumen.json`), se trata de juicios no exhaustivos donde los documentos ausentes se tratan como relevancia 0.
- **Línea base léxica de Fase I:** aunque `resultados/resumen.json` fijó *a priori* `texto_1_tfidf` como baseline (`nDCG@10 = 0.1497`, `MRR = 0.3725`), la inspección de `resultados/comparacion_configuraciones.tsv` demostró que **`texto_1_frecuencia`** fue la mejor configuración léxica real en las cinco métricas (`P@10 = 0.1533`, `R@10 = 0.1180`, `F1@10 = 0.1331`, `MRR = 0.5178`, `nDCG@10 = 0.1768`). Cumpliendo la especificación (*"BEST Stage I lexical configuration"*), la comparación principal usa `texto_1_frecuencia` y reporta `texto_1_tfidf` como referencia complementaria.
- **Línea base temática de Fase II:** según `documentacion_Fase_II/seleccion_dev.json`, las configuraciones ganadoras en desarrollo fueron **`LDA T013`** (2 temas, preprocesamiento `N2`, conteos, unigramas) y **`NMF T002`** (4 componentes, preprocesamiento `N0`, TF-IDF, unigramas). Sus listas originales de 10 palabras por tema se reutilizaron intactas sin alteración alguna.

---

## 3. Diseño metodológico y validez experimental

Se respetó estrictamente el alcance experimental de la Fase III para evitar fuga de datos (*data leakage*) y sesgos de evaluación:

- **Distinción entre paradigmas:** se diferencia explícitamente entre recuperación léxica tradicional (espacio vectorial disperso de unigramas), modelos de embeddings preentrenados sin ajuste fino (*bi-encoder* denso multilingüe), modelado temático probabilístico/matricial clásico (LDA/NMF) y modelado temático neuronal por agrupamiento de densidad (BERTopic). No se aplicó ajuste fino sobre `qrels.tsv` ni se incorporaron modelos generativos (LLM) para recuperación, agrupamiento o etiquetado automático.
- **Alcance de particiones:** en la Tarea A se evalúa *zero-shot* sobre las 15 consultas congeladas sin modificar juicios ni consultarlos durante la codificación. En la Tarea B se utiliza el corpus completo de 300 pasajes con carácter **exploratorio**, sin partición artificial *train/test*, conforme a la Sección 3 de la especificación oficial.
- **Control determinista y entorno:** semilla global `42` en Python, NumPy, PyTorch, UMAP y MDS; ejecución registrada en Windows 11, CPU de 16 núcleos lógicos (sin GPU dedicada), 16.38 GB de RAM, Python 3.14.3, `torch 2.15.0+cpu`, `sentence-transformers 6.3.0`, `transformers 5.27.0`, `bertopic 0.17.4`, `umap-learn 0.6.0` y `hdbscan 0.8.44`.

---

## 4. Arquitectura de recuperación semántica (Tarea A)

El pipeline implementado en `fase_III/scripts/01_recuperacion_semantica.py` sigue una arquitectura *bi-encoder* reproducible en cuatro etapas: (1) validación de integridad del corpus y benchmark mediante SHA-256; (2) segmentación por tokens con solapamiento y codificación de pasajes con prefijo `passage: `, agregando los vectores por documento y almacenándolos en caché (`fase_III/datos/corpus_embeddings.npy`, forma `300 × 384`, `float32`); (3) codificación de consultas con prefijo `query: `; y (4) cálculo exacto de similitud coseno mediante producto interno sobre vectores unitarios L2 y ordenamiento Top-10 determinista.

---

## 5. Selección del modelo de embeddings

Se seleccionó el modelo preentrenado **`intfloat/multilingual-e5-small`** (Wang et al., 2024; HuggingFace Hub), cuyos atributos técnicos y justificación comparativa son:

| Atributo | Especificación |
|---|---|
| Checkpoint oficial | `intfloat/multilingual-e5-small` |
| Dimensión de salida | 384 (`float32`, norma L2 unitaria) |
| Longitud máxima de secuencia | 512 tokens (subpalabras SentencePiece / XLM-R) |
| Idiomas y dominio | 100 idiomas (incluido español); entrenado explícitamente para recuperación asimétrica consulta→pasaje |
| Prefijos obligatorios | `"query: "` para consultas y `"passage: "` para documentos |
| Costo en CPU (este proyecto) | Carga: `3.01 s`; codificación de 1,441 chunks (300 pasajes) + 15 consultas: `126.33 s` totales |

**Por qué se prefirió frente a alternativas sugeridas:**
- Frente a `sentence-transformers/all-MiniLM-L6-v2` y `all-mpnet-base-v2`: ambos están optimizados para inglés, mientras que el corpus completo está en español.
- Frente a `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`: aunque soporta español y tiene 384 dimensiones, su límite de entrada es de **128 tokens** y fue entrenado para similitud simétrica de paráfrasis. En contraste, `intfloat/multilingual-e5-small` cuadruplica la ventana contextual (**512 tokens**) y está entrenado específicamente para recuperación asimétrica (*query* corta frente a *passage* extenso), reduciendo ~4× la fragmentación de pasajes literarios y ejecutándose ágilmente en CPU.

---

## 6. Representación de documentos y consultas

- **Entrada textual:** se empleó directamente el campo `text` de `datos/literature_raw_corpus.tsv` (texto literario natural con puntuación, mayúsculas y palabras funcionales) y el campo `query` de `benchmark/queries.tsv`. No se utilizó `literature_normalized_corpus.tsv` ni el preprocesamiento `N2` de Fase II, ya que los modelos *transformer* dependen de la sintaxis y cohesión discursiva original.
- **Prefijos asimétricos:** siguiendo la documentación oficial de la familia Multilingual-E5, cada ventana documental se codificó con `"passage: <texto>"` y cada consulta con `"query: <consulta>"`.
- **Trazabilidad de identificadores:** `fase_III/datos/corpus_ids.tsv` vincula de manera estricta cada fila `0..299` de `corpus_embeddings.npy` con su `fragment_id`, `book_id`, título y autor.

---

## 7. Estrategia de manejo de documentos largos (*chunking*)

La auditoría tokenizada con el tokenizador real de `intfloat/multilingual-e5-small` confirmó que **el 100 % de los pasajes (300 de 300) excede el límite de 512 tokens**:

- Longitud en palabras: mínimo = `731`, mediana = `1,068`, media = `1,074.9`, máximo = `1,483`.
- Longitud en subtokens E5: mínimo = `1,073`, mediana = `1,645`, media = `1,648.4`, máximo = `2,168`.

Truncar silenciosamente a 512 tokens habría descartado ~69 % del contenido narrativo de cada pasaje. Por ello se implementó una estrategia explícita de **ventanas deslizantes solapadas por tokens**:

- **Tamaño de ventana:** `chunk_tokens = 450` tokens de contenido (con prefijo `passage: ` y tokens especiales, cada secuencia queda en ≤ 455 tokens, estrictamente debajo de 512).
- **Solapamiento:** `overlap_tokens = 90` tokens (paso efectivo = 360 tokens), preservando continuidad entre bordes de párrafos y diálogos.
- **Volumen generado:** `1,441` chunks totales (mínimo 3, mediana 5, media `4.80`, máximo 6 chunks por documento).
- **Agregación documental:** cada chunk se codifica con normalización L2 y el vector final del documento se obtiene mediante **media ponderada por el número de tokens reales de cada ventana**, seguida de **renormalización L2 unitaria**. Este procedimiento produce exactamente un vector unitario de 384 dimensiones por pasaje, reutilizable directamente tanto en similitud coseno como en BERTopic.

---

## 8. Algoritmo de recuperación

Con los vectores documentales **D** ∈ ℝ<sup>300×384</sup> y de consulta **Q** ∈ ℝ<sup>15×384</sup> normalizados en norma L2 (‖**d**<sub>j</sub>‖<sub>2</sub> = ‖**q**<sub>i</sub>‖<sub>2</sub> = 1), la similitud coseno se calcula de forma vectorizada mediante **S** = **Q** · **D**<sup>⊤</sup>. Para cada consulta se ordenan los 300 pasajes por similitud descendente, resolviendo cualquier empate por `fragment_id` ascendente (idéntico a Fase I), y se exportan los 10 identificadores distintos con mayor puntuación en `embeddings_rankings.tsv`.

---

## 9. Metodología y métricas de evaluación de recuperación

Se reutilizaron exactamente las definiciones de `scripts/10_evaluar_benchmark.py` (verificadas automáticamente con discrepancia `< 1e-12` al recomputar `texto_1_frecuencia`):

- **Corte:** *k* = 10 documentos distintos por consulta.
- **Métricas binarias** (relevante si `rel > 0`):
  - **P@10** = (1 / 10) · Σ<sub>i=1..10</sub> I(rel<sub>i</sub> > 0); **R@10** = [Σ<sub>i=1..10</sub> I(rel<sub>i</sub> > 0)] / |R<sub>q</sub>|; **F1@10** = 2 · P@10 · R@10 / (P@10 + R@10), calculada por consulta antes de promediar.
  - **RR** = 1 / r<sub>1</sub> si existe un relevante en el Top-10 (0 en caso contrario); **MRR** es el promedio de RR sobre las 15 consultas.
- **Métrica graduada:** **nDCG@10** = DCG@10 / IDCG@10, con ganancia exponencial 2<sup>rel<sub>i</sub></sup> − 1 (rel ∈ {0, 1, 2}) y descuento log<sub>2</sub>(i + 1), preservando íntegramente los juicios graduados de `qrels.tsv`.

---

## 10. Resultados de recuperación semántica y 11. Comparación contra Fase I

### 10.1 Comparación global y por nivel de dificultad (`retrieval_averages.tsv`)

| Ámbito | Modelo | P@10 | R@10 | F1@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| **Global (15)** | Stage I best (`texto_1_frecuencia`) | **0.1533** | **0.1180** | **0.1331** | **0.5178** | **0.1768** |
| **Global (15)** | Stage I ref. a-priori (`texto_1_tfidf`) | 0.1400 | 0.1073 | 0.1213 | 0.3725 | 0.1497 |
| **Global (15)** | Embeddings (`multilingual-e5-small`) | 0.1200 | 0.0944 | 0.1056 | 0.3242 | 0.1267 |
| **Global (15)** | *Delta (Embeddings − Stage I best)* | *-0.0333* | *-0.0236* | *-0.0276* | *-0.1936* | *-0.0501* |
| **Nivel 1 · Fácil (5)** | Stage I best (`texto_1_frecuencia`) | **0.3000** | **0.2207** | **0.2540** | **0.8000** | **0.3258** |
| **Nivel 1 · Fácil (5)** | Embeddings (`multilingual-e5-small`) | 0.1400 | 0.1023 | 0.1182 | 0.2758 | 0.1271 |
| **Nivel 1 · Fácil (5)** | *Delta (Embeddings − Stage I best)* | *-0.1600* | *-0.1184* | *-0.1358* | *-0.5242* | *-0.1987* |
| **Nivel 2 · Media (5)** | Stage I best (`texto_1_frecuencia`) | 0.1000 | 0.0833 | 0.0909 | 0.4667 | 0.1386 |
| **Nivel 2 · Media (5)** | Embeddings (`multilingual-e5-small`) | **0.1200** | **0.0976** | **0.1076** | **0.5167** | **0.1722** |
| **Nivel 2 · Media (5)** | *Delta (Embeddings − Stage I best)* | *+0.0200* | *+0.0143* | *+0.0167* | *+0.0500* | *+0.0336* |
| **Nivel 3 · Difícil (5)** | Stage I best (`texto_1_frecuencia`) | 0.0600 | 0.0500 | 0.0545 | **0.2867** | 0.0660 |
| **Nivel 3 · Difícil (5)** | Embeddings (`multilingual-e5-small`) | **0.1000** | **0.0833** | **0.0909** | 0.1800 | **0.0809** |
| **Nivel 3 · Difícil (5)** | *Delta (Embeddings − Stage I best)* | *+0.0400* | *+0.0333* | *+0.0364* | *-0.1067* | *+0.0149* |

### 10.2 Resultados por consulta (`retrieval_comparison.tsv`)

| Consulta (Nivel) | Stage I best nDCG@10 | Embeddings nDCG@10 | Δ nDCG@10 | Stage I best P@10 / RR | Embeddings P@10 / RR | Resultado |
|---|---:|---:|---:|---|---|---|
| Q01 (1) | 0.3909 | 0.0694 | -0.3215 | 0.40 / 1.000 | 0.10 / 0.125 | Peor |
| Q02 (1) | 0.2558 | 0.0000 | -0.2558 | 0.20 / 0.500 | 0.00 / 0.000 | Peor |
| Q03 (1) | 0.1813 | 0.0865 | -0.0948 | 0.10 / 0.500 | 0.10 / 0.111 | Peor |
| Q04 (1) | 0.3306 | 0.1431 | -0.1876 | 0.30 / 1.000 | 0.20 / 0.143 | Peor |
| Q05 (1) | 0.4705 | 0.3365 | -0.1340 | 0.50 / 1.000 | 0.30 / 1.000 | Peor |
| Q06 (2) | 0.2690 | 0.2690 | +0.0000 | 0.10 / 1.000 | 0.10 / 1.000 | Igual |
| Q07 (2) | 0.0000 | 0.1283 | **+0.1283** | 0.00 / 0.000 | 0.20 / 0.250 | **Mejor** |
| Q08 (2) | 0.0000 | 0.1100 | **+0.1100** | 0.00 / 0.000 | 0.10 / 0.333 | **Mejor** |
| Q09 (2) | 0.2973 | 0.3538 | **+0.0566** | 0.20 / 1.000 | 0.20 / 1.000 | **Mejor** |
| Q10 (2) | 0.1269 | 0.0000 | -0.1269 | 0.20 / 0.333 | 0.00 / 0.000 | Peor |
| Q11 (3) | 0.0000 | 0.2083 | **+0.2083** | 0.00 / 0.000 | 0.20 / 0.500 | **Mejor** |
| Q12 (3) | 0.0636 | 0.0851 | **+0.0215** | 0.10 / 0.100 | 0.10 / 0.200 | **Mejor** |
| Q13 (3) | 0.0367 | 0.0000 | -0.0367 | 0.10 / 0.333 | 0.00 / 0.000 | Peor |
| Q14 (3) | 0.0000 | 0.0000 | +0.0000 | 0.00 / 0.000 | 0.00 / 0.000 | Igual |
| Q15 (3) | 0.2298 | 0.1111 | -0.1188 | 0.10 / 1.000 | 0.20 / 0.200 | Peor (nDCG) / Mejor (P@10) |

![Comparación global y por nivel de dificultad de recuperación](../resultados/visualizaciones/comparacion_recuperacion.png)

![Diferencias por consulta en nDCG@10](../resultados/visualizaciones/delta_ndcg_por_consulta.png)

### 10.3 Análisis de casos y errores de recuperación (5 casos representativos)

Los resultados globales muestran honestamente que los embeddings **no superaron en promedio global** a `texto_1_frecuencia` (`Δ nDCG@10 = -0.0501`), con 5 consultas mejoradas, 2 empatadas y 8 inferiores. Sin embargo, el desglose por dificultad expone una **complementariedad estructural nítida**:

1. **Mejora sobresaliente — `Q11` (Nivel 3):** *"La subsistencia de una persona depende de la ayuda material de otras"*. `Stage I best` obtuvo `0.0000` en todas las métricas porque los pasajes narran pobreza y dependencia económica sin mencionar literalmente «subsistencia». Los embeddings recuperaron `F0021` (*Crimen y castigo*, rel=2, rango 2) y `F0049` (*David Copperfield*, rel=2, rango 8), logrando `P@10 = 0.20`, `RR = 0.50` y `nDCG@10 = 0.2083` (`Δ = +0.2083`).
2. **Mejora conceptual — `Q07` (Nivel 2):** *"Una práctica religiosa influye en la conducta o la experiencia de los personajes"*. Frente al `0.0000` léxico, los embeddings alcanzaron `P@10 = 0.20`, `RR = 0.25` y `nDCG@10 = 0.1283` (`F0258` rel=1 y `F0261` rel=2 de *Pepita Jiménez*). Notablemente, en los rangos 1 y 2 colocaron `F0282` y `F0283` (*Retrato del artista adolescente*, novela centrada en la culpa religiosa católica), ausentes de `qrels.tsv` y por tanto penalizados como 0.
3. **Mejora en relevancia graduada — `Q09` (Nivel 2):** *"La música forma parte de una experiencia emocional o social"*. Ambos sistemas empatan en `P@10 = 0.20` y `RR = 1.00` (`F0120`, *El lobo estepario*, rango 1), pero los embeddings promueven en el rango 8 a `F0173` (*La corza blanca*, rel=2) en vez de `F0242` (*Mujercitas*, rel=1), elevando `nDCG@10` de `0.2973` a `0.3538` (`Δ = +0.0566`).
4. **Regresión por dilución en pasajes largos — `Q01` (Nivel 1):** *"Personajes que escriben, reciben o leen una carta"*. `Stage I best` logra `P@10 = 0.40`, `RR = 1.00`, `nDCG@10 = 0.3909` (`F0112`, `F0163`, `F0029`, `F0078`) gracias al emparejamiento exacto de «carta». Los embeddings descienden a `P@10 = 0.10`, `nDCG@10 = 0.0694` (`F0109`, rango 8): promediar 4–5 chunks de ~1,075 palabras diluye menciones epistolares breves dentro del tono general del pasaje.
5. **Regresión combinada con incompletitud de `qrels` — `Q02` (Nivel 1):** *"Una conversación o transacción sobre dinero, precios o pagos"*. `Stage I best` obtiene `nDCG@10 = 0.2558` (`F0024`, `F0049`), mientras embeddings marca `0.0000` en `qrels`; sin embargo, su resultado #1 (`score = 0.8818`) es `F0236` de *Misericordia* (Pérez Galdós), pasaje centrado en deudas y sustento monetario que no figuraba en el pool de juicios de Fase I.
6. **Empate exacto — `Q06` (Nivel 2):** enseñanza/aprendizaje. Ambos modelos ubican `F0164` (*Frankenstein*, rel=2) en el rango 1 (`RR = 1.00`, `nDCG@10 = 0.2690`).

---

## 12. Arquitectura de modelado temático con BERTopic (Tarea B)

En `fase_III/scripts/02_modelado_tematico_bertopic.py` se reutilizó exactamente `fase_III/datos/corpus_embeddings.npy` (verificando orden e integridad SHA-256 de los 300 pasajes) dentro del pipeline de cuatro componentes exigido por la especificación:

| Componente | Configuración exacta | Propósito |
|---|---|---|
| Embeddings | `intfloat/multilingual-e5-small` (300 × 384, L2) | Vectores semánticos documentales reutilizados de Tarea A |
| Reducción (UMAP) | `n_neighbors=15`, `n_components=5`, `min_dist=0.0`, `metric='cosine'`, `random_state=42` | Proyección no lineal de 384D a 5D preservando vecindad coseno |
| Agrupamiento (HDBSCAN) | `metric='euclidean'`, `min_samples=5`, `cluster_selection_method='eom'` | Descubrimiento basado en densidad con detección explícita de outliers (`-1`) |
| Representación (c-TF-IDF) | `CountVectorizer` unigramas español (`(?u)\b[a-záéíóúüñ]{3,}\b`, `min_df=2`, stopwords en español) + `ClassTfidfTransformer(reduce_frequent_words=True)`, `top_n_words=10` | Extracción de 10 unigramas representativos por tema |

Entre los dos experimentos se varió **únicamente** `min_cluster_size`: **`BT01` (`min_cluster_size=10`)** y **`BT02` (`min_cluster_size=20`)**, con ejecución de `0.56 s` y `0.54 s` respectivamente en CPU.

---

## 13. Resultados de modelado temático e interpretaciones manuales

### 13.1 Configuración `BT02` (`min_cluster_size=20`, 6 temas + 77 outliers [25.67 %]) — *Configuración seleccionada para visualización principal*

| ID | Docs (%) | Obras dist. | Obra dominante (%) | Top-10 palabras c-TF-IDF | Nombre temático manual e interpretación |
|---:|---:|---:|---|---|---|
| **0** | 74 (24.7 %) | 12 | *El conde de Montecristo* (27.0 %) | `dios \| niña \| señor \| conde \| ojos \| señora \| maría \| padre \| don \| alma` | **Drama moral, religión y sociedad hispánica e histórica:** macrotema transversal (12 obras: *Montecristo*, *Pazos de Ulloa*, *Sombrero de Tres Picos*, *Misericordia*, *Pepita Jiménez*, *Sonatas*) unido por conflictos de honor, fe y jerarquía social. |
| **1** | 44 (14.7 %) | 10 | *Madame Bovary* (22.7 %) | `emma \| mundo \| vida \| charles \| noche \| música \| día \| flor \| hombres \| embargo` | **Interioridad existencial, arte y desencanto burgués:** macrotema de 10 obras (*Madame Bovary*, *El lobo estepario*, *Frankenstein*, *Bola de sebo*, *El principito*) que enlaza introspección, música y conflicto vital. |
| **2** | 37 (12.3 %) | 6 | *Cumbres Borrascosas* (27.0 %) | `catherine \| sir \| señor \| doctor \| hombre \| amigo \| john \| capitán \| londres \| hermano` | **Aventura, misterio gótico y narrativa británica:** reúne 6 novelas anglosajonas (*Cumbres Borrascosas*, *Baskerville*, *La isla del tesoro*, *Las aventuras de un cadáver*) con tensión, expedición y misterio. |
| **3** | 25 (8.3 %) | 3 | *Mujercitas* (64.0 %) | `pensó \| sentía \| señora \| niños \| john \| señor \| mamá \| mente \| casa \| mejor` | **Vida familiar e interioridad doméstica:** combina *Mujercitas* (16) y *Al faro* (8) en torno a crianza, afecto materno y reflexión íntima. |
| **4** | 23 (7.7 %) | 2 | *Los tres mosqueteros* (65.2 %) | `artagnan \| rosa \| milady \| cardenal \| señor \| monseñor \| rey \| bonacieux \| espada \| hostelero` | **Aventura caballeresca e intriga cortesana (Dumas):** 100 % Alejandro Dumas (*Los tres mosqueteros* + *El tulipán negro*); fuerte anclaje de autor y personajes. |
| **5** | 20 (6.7 %) | 1 | *David Copperfield* (100.0 %) | `tía \| trot \| querido \| dije \| corazón \| contestó \| querida \| noche \| momento \| podido` | **Narrativa autobiográfica victoriana (David Copperfield):** cluster homogéneo de una sola obra (señal de voz narrativa en primera persona y personajes). |
| **-1** | 77 (25.7 %) | 10 | *Crimen y castigo* (19.5 %) | *(Outliers — excluido de métricas léxicas)* | Pasajes de obras cuya densidad local no alcanza 20 documentos (*Crimen y castigo*, *Drácula*, *Swann*, *Cándido*, *De la Tierra a la Luna*, Kafka). |

### 13.2 Configuración `BT01` (`min_cluster_size=10`, 15 temas + 59 outliers [19.67 %])

Al reducir el tamaño mínimo a 10 pasajes, `BT01` descubre **15 temas** más granulares (todos listados en `topic_representations.tsv` y `topic_profiles.tsv`): varios son temáticamente muy nítidos y multi-obra —como `T0` (*Vida familiar e interioridad doméstica*, 3 obras), `T1` (*Reflexión existencial, fantasía y música*, 5 obras: Hesse, Shelley, Saint-Exupéry, Stoker, Maupassant), `T4` (*Misterio detectivesco británico*, 3 obras), `T6` (*Costumbrismo burgués francés*, 3 obras), `T7` (*Costumbrismo español urbano y popular*: *Misericordia* + *Sombrero de Tres Picos*), `T9` (*Esteticismo modernista*, 3 obras), `T10` (*Mundo rural gallego y vida señorial*, 4 obras) y `T13` (*Conflicto religioso, culpa y amor místico*: *Pepita Jiménez* + *Retrato del artista adolescente*)—; sin embargo, **6 de sus 15 temas (40 %) colapsan en una sola obra** (`T3` *David Copperfield*, `T5` *Montecristo*, `T8` *Crimen y castigo*, `T11` *Cumbres Borrascosas*, `T12` *Drácula*, `T14` *Por el camino de Swann*), evidenciando que un umbral de 10 pasajes se acerca al tamaño de cada libro en el corpus.

---

## 14. Evaluación temática y 15. Comparación contra Fase II

### 14.1 Definición homogénea de métricas y regla de elegibilidad

Todos los modelos (`LDA T013`, `NMF T002`, `BT01`, `BT02`) se evaluaron sobre la **misma tokenización y vocabulario de referencia común** construido sobre los 300 pasajes originales de `datos/literature_raw_corpus.tsv` (`re.findall(r"[a-záéíóúüñ]{2,}", text.lower())` → 27,686 tipos únicos, 303,200 tokens), sin modificar las palabras originales de Fase II:

- **Regla de elegibilidad:** un tema califica únicamente si sus 10 palabras representativas son 10 tipos distintos presentes en el vocabulario de referencia común.
- **$C_v$ y NPMI:** implementados con la formulación exacta de Röder et al. (2015) / Palmetto (equivalente a Gensim `CoherenceModel`: ventana deslizante de 110 tokens con vectores NPMI y similitud coseno `s_one_set` para $C_v$; ventana de 10 tokens con $\epsilon = 10^{-12}$ para $C_{\text{NPMI}}$), dado que `gensim` moderno no cuenta con rueda binaria para Python 3.14.
- **Diversidad temática:** |⋃<sub>t ∈ E</sub> W<sub>t</sub>| / (10 · |E|), calculada exclusivamente sobre temas elegibles.
- **Tasa de outliers:** proporción de los 300 documentos con `topic_id = -1` (`N/A` para LDA y NMF).

### 14.2 Tabla comparativa oficial (`topic_comparison.tsv`)

| Modelo | `num_topics` | `eligible_topics` | `coherence_cv` | `npmi` | `diversity` | `outlier_rate` |
|---|---:|---:|---:|---:|---:|---:|
| **LDA** (`T013`, Fase II · N2) | 2 | 2 | 0.2383 | -0.2481 | 0.8500 | N/A |
| **NMF** (`T002`, Fase II · N0) | 4 | **0** | N/A | N/A | N/A | N/A |
| **BT01** (`min_cluster_size=10`) | 15 | 15 | **0.4809** | -0.1980 | **0.9667** | **0.1967** |
| **BT02** (`min_cluster_size=20`) | 6 | 6 | 0.3865 | **-0.1224** | 0.9000 | 0.2567 |

**Explicación crítica sobre la inelegibilidad de `NMF (T002)`:** en la Fase II, `T002` se entrenó con preprocesamiento `N0`, por lo que sus representaciones originales conservan puntuación (`»`, `—`, `...`), mayúsculas (`Raskolnikoff`, `No`, `Heathcliff`, `Holmes`), formas monosilábicas arcaicas (`á`, `ó`) y tokens híbridos (`Vd.`, `-dijo`, `D'Artagnan`). Al aplicar sin concesiones la regla de elegibilidad sobre el vocabulario alfabético de referencia común, sus 4 componentes obtuvieron solo `9`, `5`, `3` y `4` palabras válidas respectivamente (`eligible_topics = 0`), resultando en `N/A`. Esto constituye un hallazgo metodológico importante: `NMF T002` separaba los pasajes primordialmente por convenciones tipográficas y editoriales más que por léxico temático limpio. Por su parte, `LDA T013` (preprocesamiento `N2`) sí cumplió 2/2 temas elegibles, pero con vocabulario muy genérico (`dar`, `señor`, `parecer`, `hombre`) que produjo la menor coherencia $C_v$ (`0.2383`) y el peor NPMI (`-0.2481`).

![Comparación de métricas de modelado temático](../resultados/visualizaciones/comparacion_temas_metricas.png)

### 14.3 Visualizaciones de BERTopic (`BT02`, configuración justificada)

Se seleccionó **`BT02`** para las dos visualizaciones principales del informe porque logra el mejor **NPMI (`-0.1224`)**, evita la fragmentación en clusters monográficos de 1 sola obra que afecta al 40 % de `BT01`, y ofrece una lectura limpia de 6 macrotemas literarios (las visualizaciones complementarias de `BT01` se conservan en `fase_III/resultados/visualizaciones/`).

![Mapa de distancia intertemática BERTopic BT02](../resultados/visualizaciones/mapa_distancia_intertematica_BT02.png)

![Puntuaciones c-TF-IDF de palabras por tema BERTopic BT02](../resultados/visualizaciones/barras_palabras_tema_BT02.png)

![Proyección UMAP 2D de los 300 pasajes en BT02](../resultados/visualizaciones/mapa_documentos_umap_BT02.png)

### 14.4 Análisis comparativo de 6 pasajes representativos (Fase II vs. Fase III)

| Pasaje | Obra (Autor) | Fase II: LDA `T013` / NMF `T002` | Fase III: `BT01` / `BT02` | Evaluación cualitativa (sin confundir acuerdo con exactitud) |
|---|---|---|---|---|
| **`F0264`** | *Pepita Jiménez* (J. Valera) | LDA `T1` (0.506, genérico) / NMF `T0` (0.747, pronombres 1ª pers.) | `BT01 T13` (*Conflicto religioso y amor místico*) / `BT02 T0` (*Drama moral y religión*) | **Mejora clara:** el pasaje es una confesión explícita de pecado y lucha espiritual. Fase II lo diluía en pronombres y verbos comunes; `BT01` lo agrupa con *Retrato del artista adolescente* bajo léxico religioso exacto (`alma`, `dios`, `pecado`, `vicario`). |
| **`F0001`** | *Al faro* (V. Woolf) | LDA `T0` (0.997, percepción) / NMF `T0` (0.527, 1ª pers.) | `BT01 T0` / `BT02 T3` (*Vida familiar e interioridad doméstica*) | **Mejora transversal:** escena familiar de la señora Ramsay y su hijo James. BERTopic vincula semánticamente *Al faro* con *Mujercitas* en un tema genuinamente doméstico-familiar (`pensó`, `sentía`, `señora`, `niños`, `mamá`). |
| **`F0122`** | *El lobo estepario* (H. Hesse) | LDA `T0` (0.626) / NMF `T0` (0.993, pronombres) | `BT01 T1` (*Reflexión existencial, fantasía y música*) / `BT02 T1` | **Mejora transversal:** agrupa 5 novelas de distintos países y épocas (Hesse, Shelley, Saint-Exupéry, Maupassant, Stoker) por su registro especulativo, artístico y existencial. |
| **`F0212`** | *Los tres mosqueteros* (A. Dumas) | LDA `T1` (0.998) / NMF `T3` (0.984, *D'Artagnan/Athos/cardenal*) | `BT01 T2` / `BT02 T4` (*Aventura caballeresca, Dumas*) | **Resultado equivalente (anclaje por obra):** tanto NMF como `BT01`/`BT02` aíslan el universo de Dumas. El acuerdo refleja densidad de personajes e intriga cortesana, no superioridad intrínseca de un método. |
| **`F0024`** | *Crimen y castigo* (F. Dostoyevski) | LDA `T1` (0.626) / NMF `T1` (0.924, diálogo/Raskolnikoff) | `BT01 T8` (*Tormento psicológico*, 100 % obra) / **`BT02 -1` (Outlier)** | **Compromiso de granularidad / empeoramiento en `BT02`:** en `BT01` forma un tema monográfico coherente de 15 pasajes, pero al elevar `min_cluster_size=20` en `BT02` toda la novela queda sin asignar (`-1`). |
| **`F0013`** | *Cándido* (Voltaire, `dev`) | LDA `T1` (0.812) / NMF `T2` (**0.977**, *á/Holmes/páramo*) | **`BT01 -1` / `BT02 -1` (Outlier)** | **Corrección de artefacto y manejo honesto de minorías:** NMF lo asignó erróneamente al tema de Sherlock Holmes solo por la grafía antigua «á». BERTopic evita ese falso agrupamiento y reconoce a *Cándido* (8 pasajes satíricos) como atípico (`-1`) por debajo del umbral de densidad. |

---

## 16. Discusión

Los dos experimentos de Fase III convergen en una lección metodológica coherente para NLP literario sobre corpus medianos de pasajes largos (300 documentos × ~1,075 palabras):

1. **Recuperación híbrida vs. pura:** los embeddings multilingües densos (`intfloat/multilingual-e5-small`) capturan paráfrasis conceptuales y motivos abstractos (superando a Fase I en Niveles 2 y 3), pero la agregación por *mean-pooling* sobre ~4.8 chunks suaviza señales léxicas locales donde `texto_1_frecuencia` sobresale (Nivel 1). En escenarios reales, un enfoque híbrido (fusión de rangos RRF o MaxSim por chunk) es teóricamente más sólido que sustituir por completo la búsqueda léxica.
2. **Tensión entre coherencia léxica y transversalidad literaria en BERTopic:** `BT01` obtiene mejor $C_v$ (`0.4809`) y diversidad (`0.9667`), pero parte de esa ganancia proviene de aislar novelas individuales con nombres propios exclusivos. `BT02` sacrifica cobertura (+6 puntos porcentuales de outliers) a cambio de temas genuinamente multi-obra y mejor coocurrencia local (`NPMI = -0.1224`). Evaluar solo una métrica automática sin leer los pasajes ni revisar la concentración por obra conduciría a conclusiones engañosas.

---

## 17. Limitaciones

1. **Incompletitud de `qrels.tsv`:** el benchmark contiene 190 juicios sobre 300 × 15 = 4,500 pares posibles; varios pasajes pertinentes recuperados por embeddings no fueron juzgados en Fase I y se penalizan como 0.
2. **Compresión de pasajes extensos en un solo vector:** promediar ~4.8 ventanas de 450 tokens facilita la reutilización directa en BERTopic, pero atenúa eventos puntuales en recuperación de Nivel 1.
3. **Tamaño del corpus (300 pasajes, 8–20 por obra):** con `min_cluster_size=10` HDBSCAN tiende a separar novelas extensas; con `min_cluster_size=20` las obras con menos de 20 pasajes y tono distintivo (*Cándido*, *El proceso*, *Crimen y castigo*) pasan a outliers (`25.67 %`).
4. **Cómputo en CPU y ausencia de `gensim` binario en Python 3.14:** se restringió la exploración a un modelo compacto y se implementó $C_v$/NPMI con la formulación exacta de Röder et al. (2015) en NumPy puro.
5. **Validación cualitativa:** las etiquetas temáticas manuales fueron asignadas por el equipo a partir de palabras c-TF-IDF y pasajes representativos, sin evaluación inter-anotador externa.

---

## 18. Conclusiones

1. Se completaron de forma ejecutable, verificada y reproducible las Tareas A y B y la interfaz integrada de la Fase III, protegiendo al 100 % los archivos de Fases I y II.
2. En recuperación semántica, `intfloat/multilingual-e5-small` con chunking solapado (450/90 tokens) obtuvo un desempeño global inferior a `texto_1_frecuencia` (`nDCG@10: 0.1267 vs. 0.1768`), pero **superó a la mejor línea base léxica en consultas de dificultad media (`+0.0336` nDCG@10, mejor en las 5 métricas) y difícil (`+66.7 %` en P@10/R@10/F1@10 y `+0.0149` en nDCG@10)**, rescatando consultas donde el método léxico marcaba `0.0000` (`Q07`, `Q08`, `Q11`).
3. En modelado temático, ambas configuraciones de BERTopic superaron claramente a `LDA T013` en $C_v$ (`0.4809` y `0.3865` vs. `0.2383`), `NPMI` (`-0.1980` y `-0.1224` vs. `-0.2481`) y diversidad (`0.9667` y `0.9000` vs. `0.8500`), mientras que `NMF T002` resultó inelegible (`0/4` temas válidos) por su dependencia de signos y ortografía del preprocesamiento `N0`.
4. `BT02` se justifica como configuración preferida para análisis temático transversal por equilibrar el mejor `NPMI`, la formación de macrotemas multi-obra y la legibilidad interpretativa, reconociendo explícitamente su tasa de outliers de `25.67 %`.

---

## 19. Instrucciones de reproducibilidad

Desde la raíz del proyecto en Windows PowerShell:

```powershell
python -m venv fase_III/.venv_faseIII
.\fase_III\.venv_faseIII\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\fase_III\.venv_faseIII\Scripts\python.exe -m pip install -r fase_III/requirements_faseIII.txt

.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/01_recuperacion_semantica.py
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/02_modelado_tematico_bertopic.py
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/03_visualizaciones.py --modelo-bt BT02
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/04_interfaz_fase_iii.py comparar
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/05_generar_pdf_informe.py
```

---

## 20. Referencias

- Grootendorst, M. (2022). *BERTopic: Neural topic modeling with a class-based TF-IDF procedure*. arXiv:2203.05794.
- McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*. arXiv:1802.03426.
- McInnes, L., Healy, J., & Astels, S. (2017). *hdbscan: Hierarchical density based clustering*. Journal of Open Source Software, 2(11), 205.
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. Proceedings of EMNLP-IJCNLP 2019.
- Röder, M., Both, A., & Hinneburg, A. (2015). *Exploring the Space of Topic Coherence Measures*. Proceedings of WSDM 2015, 399–408.
- Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv:2402.05672.
