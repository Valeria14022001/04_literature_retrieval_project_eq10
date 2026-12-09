# Guía de Defensa — Proyecto de PLN, Fase III (Equipo 10)

**Integrantes:** Juárez Ramírez Roxana Jimena y Reynoso Ortega Valeria  
**Institución:** Instituto Politécnico Nacional · Escuela Superior de Cómputo (ESCOM) · 6AM1  
**Propósito:** Preparar la exposición oral y las respuestas a preguntas técnicas del docente sobre la Fase III, respaldadas exclusivamente en resultados reales ejecutados.

---

## 1. Resumen ejecutivo: ¿qué se implementó?

La Fase III extiende el sistema literario de 300 pasajes en español (33 obras, 26 autores) sin alterar ningún archivo de las Fases I y II, incorporando tres entregables ejecutables y reproducibles dentro de `fase_III/`:

1. **Tarea A — Recuperación semántica densa (`01_recuperacion_semantica.py`):**
   - Modelo preentrenado único: `intfloat/multilingual-e5-small` (384 dimensiones, ventana de 512 tokens, sin ajuste fino).
   - Segmentación (*chunking*) por ventanas solapadas de 450 tokens (solapamiento de 90 tokens) con agregación por media ponderada por longitud y renormalización L2, evitando truncar el 100 % de los pasajes largos (1,073–2,168 tokens).
   - Prefijos oficiales asimétricos (`passage: ` para pasajes y `query: ` para consultas), similitud coseno y evaluación exacta sobre las 15 consultas y 190 juicios congelados de Fase I.
2. **Tarea B — Modelado temático semántico con BERTopic (`02_modelado_tematico_bertopic.py`):**
   - Reutilización exacta de los 300 embeddings cacheados de Tarea A (mismo orden, checkpoint e IDs).
   - Reducción UMAP fija (`n_neighbors=15`, `n_components=5`, `min_dist=0.0`, `metric='cosine'`, `random_state=42`) y agrupamiento HDBSCAN euclídeo (`min_samples=5`), comparando `BT01` (`min_cluster_size=10`) y `BT02` (`min_cluster_size=20`).
   - Representación c-TF-IDF con unigramas en español (10 palabras por tema) y evaluación homogénea contra las representaciones originales sin modificar de Fase II (`LDA T013` y `NMF T002`).
3. **Interfaz CLI integrada (`04_interfaz_fase_iii.py`) y visualizaciones (`03_visualizaciones.py`):**
   - Permite alternar entre la mejor recuperación léxica de Fase I (`texto_1_frecuencia`) y la recuperación semántica de Fase III, inspeccionar el tema BERTopic (nombre manual, palabras clave o estado de outlier `-1`) de cualquier pasaje y desplegar las comparaciones oficiales.

---

## 2. Decisiones metodológicas clave y su justificación

| Decisión | Alternativa descartada | Justificación técnica |
|---|---|---|
| Entrada: `datos/literature_raw_corpus.tsv` (`text`) | `literature_normalized_corpus.tsv` o `N2` | Los transformers preentrenados necesitan sintaxis, puntuación y palabras funcionales naturales; lematizar o eliminar stopwords destruye contexto semántico. |
| Modelo: `intfloat/multilingual-e5-small` | `paraphrase-multilingual-MiniLM-L12-v2` (128 tokens) / `all-mpnet-base-v2` (inglés) | Entrenado específicamente para recuperación asimétrica multilingüe (incluye español) y ventana de 512 tokens (4× mayor que MiniLM-L12, reduciendo la fragmentación en pasajes largos y viable en CPU en ~2 min). |
| Chunking solapado (450/90) + media ponderada L2 | Truncamiento a 512 tokens | El 100 % de los 300 pasajes supera 512 tokens (mediana = 1,645 tokens); truncar habría descartado ~70 % de cada pasaje literario. |
| Baseline léxica principal: `texto_1_frecuencia` | Usar solo `texto_1_tfidf` | En `resultados/comparacion_configuraciones.tsv`, `texto_1_frecuencia` superó a `texto_1_tfidf` en las 5 métricas (`nDCG@10=0.1768` vs `0.1497`, `MRR=0.5178` vs `0.3725`). Se reporta `texto_1_tfidf` como referencia secundaria. |
| Sin partición train/test en Tarea B | Partición 70/15/15 como en Fase II | La especificación establece que Tarea B es descubrimiento temático exploratorio sobre el corpus completo (300 pasajes) y no desempeño *held-out*. |
| Sin ajuste fino ni LLM generativo | Fine-tuning sobre `qrels` o etiquetado con LLM | Evita fuga de datos (*data leakage*) sobre el benchmark congelado y cumple estrictamente el alcance del curso. |
| Visualizaciones principales: `BT02` (secundarias: `BT01`) | Mostrar solo `BT01` | `BT02` (6 temas) logra el mejor `NPMI` (`-0.1224`), agrupa 3 macrotemas genuinamente multi-obra (12, 10 y 6 obras) y evita la sobrefragmentación por novela individual de `BT01` (6/15 temas de 1 sola obra). |

---

## 3. Qué mide cada métrica (explicación breve para defensa)

### Recuperación (corte $k=10$)
- **P@10:** fracción de los 10 pasajes recuperados con relevancia $> 0$ en `qrels.tsv`. Mide pureza inmediata del Top-10.
- **R@10:** fracción de todos los relevantes conocidos de esa consulta (12–15 por consulta) presentes en el Top-10.
- **F1@10:** media armónica entre P@10 y R@10, calculada por consulta antes de promediar.
- **MRR (Mean Reciprocal Rank):** promedio de $1/\text{rango}$ del primer pasaje relevante encontrado dentro del Top-10 (0 si no hay ninguno). Penaliza retrasar el primer acierto.
- **nDCG@10:** evalúa tanto la posición como el grado de relevancia (`rel` ∈ {1, 2}) usando ganancia exponencial $2^{\text{rel}}-1$ y descuento $\log_2(i+1)$, normalizado contra el ordenamiento ideal de `qrels.tsv`.

### Modelado temático (sobre vocabulario de referencia común de 27,686 tipos en los 300 pasajes)
- **Temas elegibles:** temas (excluyendo `-1`) cuyas 10 palabras representativas originales son 10 palabras distintas presentes en el vocabulario de referencia común (alfabético en minúsculas).
- **Coherencia $C_v$ (Röder et al., 2015):** mide consistencia contextual de las 10 palabras usando vectores de NPMI en ventanas deslizantes de 110 tokens y similitud coseno contra el conjunto del tema (mayor = mejor cohesión contextual).
- **NPMI ($C_{\text{NPMI}}$):** promedio de información mutua puntual normalizada por pares en ventanas deslizantes cortas de 10 tokens (rango $[-1, 1]$; en corpus literarios pequeños de 300 pasajes suele ser negativo, y valores menos negativos indican mayor coocurrencia local real).
- **Diversidad temática:** $|\bigcup_{t} W_t| / (10 \cdot T_{\text{elegibles}})$. Vale 1.0 si ningún tema repite palabras clave.
- **Tasa de outliers:** proporción de los 300 pasajes asignados al tópico `-1` por HDBSCAN (`N/A` en LDA y NMF porque asignan pesos a todos los documentos).

---

## 4. Qué demuestran realmente los resultados

### Tarea A — Recuperación semántica
- **Global (15 consultas):** Embeddings (`nDCG@10=0.1267`, `P@10=0.1200`, `MRR=0.3242`) **no superan** a `Stage I best (texto_1_frecuencia)` (`nDCG@10=0.1768`, `P@10=0.1533`, `MRR=0.5178`).
- **Patrón estructural por dificultad (hallazgo central):**
  - **Nivel 1 (fácil, objetos concretos):** Léxico domina ampliamente (`nDCG@10: 0.3258 vs 0.1271`), porque la coincidencia exacta de palabras como *carta*, *dinero* o *muebles* detecta escenas puntuales que el *mean-pooling* de 4–5 chunks diluye en pasajes de >1,000 palabras.
  - **Nivel 2 (media, situacional):** Embeddings superan en las **5 métricas** (`nDCG@10: 0.1722 vs 0.1386`, `MRR: 0.5167 vs 0.4667`), rescatando `Q07` (religión) y `Q08` (cuidados de salud) desde `0.0000`.
  - **Nivel 3 (difícil, abstracto):** Embeddings mejoran `P@10` (+66.7 %: `0.10 vs 0.06`), `R@10`, `F1@10` y `nDCG@10` (`0.0809 vs 0.0660`), rescatando `Q11` (dependencia material, `nDCG@10=0.2083 vs 0.0000`).

### Tarea B — Modelado temático con BERTopic
- **Tabla comparativa:**
  - `LDA (T013)`: 2 temas, 2 elegibles, `C_v=0.2383`, `NPMI=-0.2481`, `div=0.8500`, `outliers=N/A`.
  - `NMF (T002)`: 4 temas, **0 elegibles**, `C_v=N/A`, `NPMI=N/A`, `div=N/A`, `outliers=N/A` (debido a puntuación y tokens `N0` como `—`, `...`, `»`, `Vd.`, `-dijo`).
  - `BT01 (mcs=10)`: 15 temas, 15 elegibles, `C_v=0.4809`, `NPMI=-0.1980`, `div=0.9667`, `outliers=19.67%` (59/300).
  - `BT02 (mcs=20)`: 6 temas, 6 elegibles, `C_v=0.3865`, `NPMI=-0.1224`, `div=0.9000`, `outliers=25.67%` (77/300).
- **Interpretación crítica:** BERTopic supera a `LDA T013` en coherencia $C_v$, NPMI y diversidad, y elimina artefactos ortográficos (p. ej., `F0013` *Cándido* ya no se confunde con *Sherlock Holmes* por usar la preposición arcaica «á»). Sin embargo, con `min_cluster_size=10`, 6 de los 15 temas de `BT01` son clusters de una sola novela (efecto de universo narrativo/personajes); al elevar a `min_cluster_size=20` (`BT02`), emergen 3 macrotemas genuinamente transversales (hasta 12 obras), a costa de aumentar outliers a 25.67 %.

---

## 5. Preguntas probables del profesor y respuestas modelo

1. **¿Por qué los embeddings tuvieron menor nDCG@10 global que `texto_1_frecuencia`? ¿Falló el modelo?**
   > No falló: reveló un fenómeno documentado en recuperación sobre documentos largos. Nuestros pasajes miden ~1,075 palabras (~1,648 tokens), por lo que representar todo el pasaje con un único vector promediado (*mean-pooling* de ~4.8 chunks) suaviza menciones locales concretas de consultas fáciles (`Q01`–`Q05`). En cambio, en consultas de dificultad media y difícil (Niveles 2 y 3), donde importa la paráfrasis y el concepto abstracto (*dependencia material*, *práctica religiosa*, *cuidados de salud*), los embeddings superaron a la línea base léxica en P@10, R@10, F1@10 y nDCG@10. Además, `qrels.tsv` tiene juicios incompletos (190 pares), de modo que varios pasajes semánticamente pertinentes recuperados por embeddings (como *Retrato del artista adolescente* en `Q07` o *Misericordia* en `Q02`) figuran como no juzgados (0).

2. **¿Por qué `NMF (T002)` obtuvo `0` temas elegibles y `N/A` en coherencia?**
   > En la Fase II, `T002` se seleccionó sobre el preprocesamiento `N0`, que conserva puntuación (`—`, `...`, `»`), mayúsculas (`Raskolnikoff`, `Holmes`) y abreviaturas editoriales (`Vd.`, `-dijo`, `á`). Cumpliendo estrictamente la especificación de Fase III —no alterar las palabras originales de Fase II y exigir 10 palabras distintas válidas dentro del vocabulario alfabético de referencia común—, ninguno de sus 4 temas alcanzó las 10 palabras válidas (obtuvieron 9, 5, 3 y 4). Esto evidencia empíricamente que `NMF T002` capturaba señales estilísticas/tipográficas de `N0` más que vocabulario temático limpio.

3. **¿Cómo evitaron truncar los pasajes literarios de >1,000 palabras?**
   > Verificamos con el tokenizador real de `intfloat/multilingual-e5-small` que 300/300 pasajes excedían los 512 tokens (mínimo 1,073, máximo 2,168). Segmentamos cada documento en ventanas solapadas de 450 tokens de contenido con solapamiento de 90 tokens (paso 360), añadiendo el prefijo `passage: ` a cada ventana (total ≤ 455 < 512 tokens), normalizamos cada vector de ventana y calculamos su media ponderada por longitud seguida de renormalización L2.

4. **¿Por qué eligieron `BT02` (y no `BT01`) para las visualizaciones principales si `BT01` tiene mayor $C_v$?**
   > `BT01` logra mayor $C_v$ (`0.4809` vs `0.3865`) y menor tasa de outliers (`19.67 %` vs `25.67 %`), pero al inspeccionar las obras dentro de cada cluster descubrimos que 6 de sus 15 temas corresponden 100 % a una sola novela (*David Copperfield*, *Montecristo*, *Crimen y castigo*, *Cumbres Borrascosas*, *Drácula*, *Swann*): su mayor $C_v$ se beneficia de la coocurrencia de nombres propios dentro de una misma obra. `BT02` logra el mejor `NPMI` (`-0.1224`), consolida 3 macrotemas genuinamente inter-obra (12, 10 y 6 novelas) y produce visualizaciones limpias con 6 temas; no obstante, también generamos y conservamos las visualizaciones de `BT01` para comparación completa.

5. **¿Qué mejoras propondrían para una Fase IV sin caer en fuga de datos?**
   > (a) Recuperación a nivel de *chunk* con agregación MaxSim (puntuación máxima por ventana) en lugar de solo *mean-pooling*, para no diluir escenas locales; (b) recuperación híbrida léxica + densa mediante *Reciprocal Rank Fusion* (RRF), combinando la fuerza léxica de Nivel 1 con la semántica de Niveles 2 y 3; y (c) ampliación del pool de validación humana de `qrels.tsv` incluyendo los Top-10 de embeddings.
