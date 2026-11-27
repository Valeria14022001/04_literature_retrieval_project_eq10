# LDA frente a NMF — paso 6

## Alcance y adaptación docente
Se conserva `referencias/docente/lda_pipeline.py`. Se reutiliza su estructura CountVectorizer → LatentDirichletAllocation, semilla 42, palabras por tema, perplejidad y distribución temática. Se adapta el corpus a español, los tokens a N0/N1/N2 y la evaluación a train/dev por libro. Se extiende el patrón a TF-IDF → NMF. No se usa SVD, clasificación supervisada ni etiquetas para ajustar; título/autor/obra solo interpretan salidas.

Los 210 pasajes train ajustan representación y modelo; los 45 dev reciben transform. Los 45 test no se transformaron ni evaluaron en este paso. El entorno es el mismo entorno independiente del paso 4, sin nuevas dependencias.

## Búsqueda y parámetros
32 ensayos: 31 del plan inicial y una variante reducida de regularización después de detectar colapso de componentes. Se varían normalización; unigramas/unigramas+bigramas; umbrales docente (min_df=3, max_df=.85), filtrado (2,.95) y amplio (1,1.0); siempre con max_features=5000 tomado del ejemplo del profesor. Son representaciones nuevas ajustadas con train, sin alterar las matrices anteriores.

Se comparan 2/4/6/8 temas. LDA prueba max_iter=15/30/50, batch/online y priors por defecto (1/k) frente a doc_topic_prior=.1 y topic_word_prior=.01, separados y combinados. NMF prueba max_iter=100/200/400, nndsvda/nndsvd/random, alpha_W=0/.0001, alpha_H=0/.01 y l1_ratio=0/.5. T032 reduce alpha_W a .000001 y alpha_H a .00001 con l1_ratio=.5 para contrastar el colapso T031. No se realizó búsqueda exhaustiva ni se seleccionó un ganador usando test.

## Métricas y límites de comparación
- LDA: perplejidad train/dev. Solo comparar ensayos LDA con el mismo comparison_group, vocabulario y corpus de evaluación. No usar valores de normalizaciones o vocabularios diferentes para declarar superioridad.
- NMF: norma Frobenius ||X-WH||, calculada de nuevo con los factores de transform; no incluye el término de regularización del objetivo. Comparar solo sobre la misma representación, documentos y escala. El valor puede diferir del atributo reconstruction_err_ del ajuste porque se vuelve a inferir W.
- Coherencia documental UMass: promedio de 45 pares ordenados de las diez palabras principales, log((D(w_m,w_l)+1)/D(w_l)), con coocurrencia binaria por documento de train. Es una medida auxiliar sensible a stopwords, nombres y frecuencia; no demuestra coherencia semántica y no equivale a una ventana léxica.
- Redundancia: Jaccard medio y máximo entre conjuntos de diez palabras de cada pareja de temas. Menor solapamiento no garantiza temas mejores.

La perplejidad y Frobenius no se comparan numéricamente entre sí. Los pesos LDA suman uno. En NMF topic_weight contiene factores crudos no negativos; row_normalized_weight divide por la suma de cada fila solo para visualización relativa, sin convertirlos en probabilidades calibradas. Los pasajes se ordenan por peso crudo dentro de cada tema, no comparando escalas entre temas.

## Referencias cualitativas de cuatro temas
T005 y T006 usan N2, unigramas y los umbrales docentes. Son referencias comparables para explicar efectos, no selección final del paso 7.

| Ensayo | Método | Métrica propia dev | UMass train medio | Jaccard top10 medio |
|---|---|---:|---:|---:|
| T005 | LDA (perplexity) | 6339.9788 | -0.6765 | 0.0690 |
| T006 | NMF (frobenius_reconstruction_error) | 6.1979 | -0.6834 | 0.0175 |

Las interpretaciones siguientes son revisión asistida de las palabras y pasajes; no validación humana independiente. Los temas tienen IDs arbitrarios y no se alinean por número entre algoritmos.

### T005, tema 0

Diez palabras: maría, ojo, pepita, amor, alma, mano, también, rosario, sentir, querer.

Pasajes: F0300 — Sonata de primavera, F0297 — Sonata de primavera, F0296 — Sonata de primavera.

Afectividad y descripción corporal, mezcladas con nombres. F0300 y F0297 muestran la relación con María Rosario; amor/alma/ojos apoyan una lectura afectiva, pero los dos ejemplos pertenecen a Sonata de primavera. Pepita introduce otra obra: la coherencia no demuestra un tema transversal validado.

Entre los diez pasajes con mayor peso, la obra más frecuente es sonata_de_primavera-ramon_maria_del_valle-inclan (60%) y el autor más frecuente Ramon María del Valle Inclán (60%).

### T005, tema 1

Diez palabras: señor, hombre, día, deber, querer, bien, dar, amigo, dos, casa.

Pasajes: F0175 — La isla del tesoro, F0042 — Cumbres Borrascosas, F0195 — Las aventuras de un cadaver.

Vocabulario narrativo y social muy general. F0175 describe preparativos de una expedición y F0042 una relación de dominación y educación en Cumbres Borrascosas. La coincidencia señor/hombre/día/amigo no sostiene un motivo único: tema difuso y mezcla de escenas.

Entre los diez pasajes con mayor peso, la obra más frecuente es la_isla_del_tesoro-robert_louis_stevenson (30%) y el autor más frecuente Robert Louis Stevenson (40%).

### T005, tema 2

Diez palabras: pensar, querer, dar, parecer, sentir, ahora, día, volver, casa, mirar.

Pasajes: F0185 — La metamorfosis, F0004 — Al faro, F0221 — Los tres mosqueteros.

Pensamiento, percepción y vida cotidiana. F0185 presenta la economía familiar de Gregorio y F0004 las aspiraciones de Tansley. Puede sugerir interioridad y condiciones de vida, pero pensar/querer/dar/casa también son palabras generales; se solapa con otros temas de LDA.

Entre los diez pasajes con mayor peso, la obra más frecuente es la_metamorfosis-kafka_franz (30%) y el autor más frecuente Franz Kafka (30%).

### T005, tema 3

Diez palabras: rosa, micawber, mil, cornelius, luna, tulipán, principito, boxtel, responder, tierra.

Pasajes: F0162 — El tulipán negro, F0157 — El tulipán negro, F0072 — De la Tierra a la Luna.

Mezcla de vocabularios de obras/personajes. F0162 y F0157 se relacionan con Cornelius, Rosa y Boxtel en El tulipán negro; luna/principito/Micawber en la lista indican otros universos narrativos. No se asigna una etiqueta temática única a esta mezcla.

Entre los diez pasajes con mayor peso, la obra más frecuente es el_tulipan_negro-alejandro_dumas_padre (50%) y el autor más frecuente Alejandro Dumas (50%).

### T006, tema 0

Diez palabras: gregorio, pensar, dar, querer, deber, sentir, señora, señor, casa, día.

Pasajes: F0005 — Al faro, F0228 — Madame Bovary, F0224 — Madame Bovary.

Factor residual amplio de vida cotidiana e interioridad. F0005 muestra pensamientos del señor Ramsay y F0228 la experiencia de Emma. Aunque Gregorio aparece en las palabras, estos ejemplos no son del mismo personaje ni obra: el factor reúne vocabulario narrativo general.

Entre los diez pasajes con mayor peso, la obra más frecuente es david_copperfield-charles_dickens (30%) y el autor más frecuente Charles Dickens (30%).

### T006, tema 1

Diez palabras: á, doctor, ar, sir, holmes, páramo, silver, mortimer, enrique, stapleton.

Pasajes: F0143 — El sabueso de los Baskerville, F0146 — El sabueso de los Baskerville, F0141 — El sabueso de los Baskerville.

Investigación y edición antigua, con fuerte señal de obra. F0143 y F0146 pertenecen a El sabueso de los Baskerville y describen la leyenda, pistas y un retrato. Holmes/Mortimer/páramo dan coherencia local; á y ar sugieren también ortografía o errores lingüísticos heredados. Silver introduce vocabulario de otra obra.

Entre los diez pasajes con mayor peso, la obra más frecuente es el_sabueso_de_los_baskerville-conan_doyle_arthur (70%) y el autor más frecuente Arthur Conan Doyle (70%).

### T006, tema 2

Diez palabras: d'artagnan, athos, señor, milady, cardenal, tréville, rey, vuestro, porthos, vo.

Pasajes: F0223 — Los tres mosqueteros, F0208 — Los tres mosqueteros, F0212 — Los tres mosqueteros.

Factor dominado por Los tres mosqueteros y sus personajes. F0223 y F0208 tratan sucesos de la corte y acciones de D’Artagnan. D’Artagnan/Athos/Milady/cardenal facilitan interpretar la obra, pero no prueban un tema literario independiente de sus nombres.

Entre los diez pasajes con mayor peso, la obra más frecuente es los_tres_mosqueteros-alejandro_dumas_padre (100%) y el autor más frecuente Alejandro Dumas (100%).

### T006, tema 3

Diez palabras: swann, odette, verdurin, abuelo, forcheville, señora, persona, amigo, cosa, charlus.

Pasajes: F0277 — Por el Camino de Swann, F0278 — Por el Camino de Swann, F0276 — Por el Camino de Swann.

Factor dominado por Por el camino de Swann. F0277 expresa celos y sufrimiento; F0278 muestra conversación social sobre arte. Swann/Odette/Verdurin permiten reconocer el universo narrativo, pero la diversidad de escenas muestra que el factor agrupa principalmente por obra/personajes.

Entre los diez pasajes con mayor peso, la obra más frecuente es por_el_camino_de_swann-marcel_proust (100%) y el autor más frecuente Marcel Proust (100%).

## Pesos de cinco pasajes de desarrollo
Se eligió el primer fragmento por ID de cada obra de dev: regla determinista que cubre las cinco obras, sin buscar ejemplos por sus pesos. Tabla de las dos referencias; en NMF se muestran pesos normalizados por fila para facilitar lectura, mientras los factores originales permanecen en los TSV.

| Fragmento | Obra | LDA T005, temas 0–3 | NMF T006, factores 0–3 normalizados |
|---|---|---|---|
| F0009 | Bola de sebo | 0.068 / 0.356 / 0.470 / 0.106 | 0.737 / 0.103 / 0.126 / 0.034 |
| F0013 | Candido o el optimismo | 0.121 / 0.655 / 0.143 / 0.081 | 0.014 / 0.980 / 0.006 / 0.000 |
| F0110 | El extraño caso del Dr. Jekyll y Mr. Hyde | 0.023 / 0.523 / 0.454 / 0.001 | 0.599 / 0.273 / 0.042 / 0.086 |
| F0199 | Los pazos de Ulloa | 0.098 / 0.690 / 0.195 / 0.017 | 0.191 / 0.745 / 0.022 / 0.042 |
| F0242 | Mujercitas | 0.049 / 0.245 / 0.705 / 0.001 | 0.802 / 0.045 / 0.000 / 0.152 |

Las obras dev no figuran en train. Una gran concentración de sus pesos en el factor narrativo general no demuestra ausencia de motivos; puede reflejar generalización limitada a libros nuevos y tópicos entrenados alrededor de nombres específicos. No convertir argmax de los temas en etiquetas correctas.

## Comparación argumentada
En las referencias, LDA produce mezclas de vocabulario narrativo, afectividad y nombres; algunos temas comparten términos generales. NMF presenta menor solapamiento top10, pero varios factores se reconocen principalmente por obra/personajes. En ambos casos hay que distinguir coherencia local de una obra de descubrimiento de motivos transversales. Los nombres propios no se eliminaron retrospectivamente tras ver resultados.

N0 conserva puntuación y palabras funcionales; su coocurrencia frecuente puede mejorar artificialmente UMass. N1/N2 hacen más visible el vocabulario de contenido sin garantizar temas interpretables. Los distintos umbrales cambian el espacio: no comparar directamente sus perplejidades o errores. Los experimentos de iteraciones, priors, inicialización y regularización quedan registrados por separado.

La selección final queda para paso 7 y debe combinar métricas dentro de grupos comparables, redundancia, concentración por obra y lectura de pasajes. Las referencias T005/T006 no se declaran ganadoras.

## Ensayos degenerados y convergencia
T031 colapsó todas sus componentes NMF a cero por regularización. Se conserva en experiments.tsv como failed_zero_components, sin pesos, palabras o pasajes ficticios ni modelo utilizable. T032 permite comprobar una regularización más débil. Las advertencias y el número real de iteraciones están registrados; no se suprimen en los resultados.

El transform de NMF es una optimización y sus tolerancias pueden depender del lote. La verificación de carga compara el mismo lote completo de desarrollo; no exige igualdad exacta de una inferencia realizada con un tamaño de lote diferente.

## Reproducibilidad y archivos
Desde la raíz, ejecutar `.venv/Scripts/python.exe scripts/06_comparar_temas.py` y después `.venv/Scripts/python.exe scripts/06b_documentar_temas.py`. Los scripts escriben en las mismas rutas; versionar antes de modificar entradas o configuraciones.

- config/temas_plan.json: parámetros y búsqueda.
- resultados/temas/experiments.tsv: métricas, grupos de comparación, estado y advertencias.
- topic_results.tsv: pesos crudos y normalizados train/dev.
- topic_words.tsv, representative_passages.tsv: diez palabras y tres textos originales por tema de cada ensayo válido.
- topic_profiles.tsv, coherence.tsv: concentración por obra/autor y coherencia.
- dev_example_weights.tsv: pesos de los cinco ejemplos en todos los ensayos válidos.
- resultados/temas/<id>/: factores, vocabulario e IDs.
- modelos/temas/: Pipelines ajustados con train.
- summary.json y verification.json: límites y controles.

No se generó perplejidad ni inferencia de test. Esa evaluación corresponde al paso 8 después de seleccionar configuraciones.

## Métricas dentro del vocabulario N2 de referencia

| Ensayo | Método | Temas | Etapa | Métrica dev propia | UMass | Jaccard |
|---|---|---:|---|---:|---:|---:|
| T005 | LDA | 4 | normalizacion | 6339.9788 | -0.6765 | 0.0690 |
| T006 | NMF | 4 | normalizacion | 6.1979 | -0.6834 | 0.0175 |
| T013 | LDA | 2 | numero_temas | 4047.4786 | -0.3297 | 0.1765 |
| T014 | NMF | 2 | numero_temas | 6.2008 | -0.8070 | 0.0000 |
| T015 | LDA | 6 | numero_temas | 9746.6141 | -0.6496 | 0.0707 |
| T016 | NMF | 6 | numero_temas | 6.1955 | -0.6290 | 0.0035 |
| T017 | LDA | 8 | numero_temas | 13418.1099 | -0.8502 | 0.0697 |
| T018 | NMF | 8 | numero_temas | 6.1938 | -0.6642 | 0.0038 |
| T019 | LDA | 4 | iteraciones | 6363.8639 | -0.7076 | 0.0886 |
| T020 | LDA | 4 | iteraciones | 6304.3000 | -0.6548 | 0.0567 |
| T021 | NMF | 4 | iteraciones | 6.1979 | -0.6834 | 0.0175 |
| T022 | NMF | 4 | iteraciones | 6.1979 | -0.6834 | 0.0175 |
| T023 | LDA | 4 | learning_method | 4142.9462 | -1.1612 | 0.0088 |
| T024 | LDA | 4 | priors | 6375.0800 | -0.6749 | 0.0777 |
| T025 | LDA | 4 | priors | 24227.9398 | -0.6577 | 0.0886 |
| T026 | LDA | 4 | priors | 24810.7081 | -0.6168 | 0.0886 |
| T027 | NMF | 4 | init | 6.1980 | -0.6834 | 0.0175 |
| T028 | NMF | 4 | init | 6.3576 | -0.6222 | 0.0175 |
| T029 | NMF | 4 | regularizacion | 6.1980 | -0.6834 | 0.0175 |
| T030 | NMF | 4 | regularizacion | 6.1979 | -0.6834 | 0.0175 |
| T032 | NMF | 4 | revision_regularizacion | 6.1963 | -0.6987 | 0.0175 |
