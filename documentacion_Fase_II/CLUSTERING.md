# Comparación de agrupamiento — paso 5

## Alcance y base docente
Se adaptó `referencias/docente/clustering_texto_pipeline_svd.py`: Pipeline de representación, SVD opcional, Normalizer, KMeans, silhouette, predict y palabras en el espacio original. Se reemplazó 20 Newsgroups por los pasajes españoles y se añadieron aglomerativo, dev, experimentos controlados y exportación. No se usan etiquetas para ajustar. No se ejecutó descarga de datos del ejemplo.

Los Pipelines completos reciben tokens_json producidos exclusivamente de text. Se ajustan solo con 210 fragmentos train; los 45 dev sirven para comparación exploratoria. Los 45 test permanecen sin asignar ni evaluar en este paso. El preprocesamiento, particiones y representaciones anteriores se mantienen.

## Búsqueda realizada
48 ensayos, sin búsqueda cartesiana exhaustiva: 18 combinaciones de N0/N1/N2 × binaria/frecuencia/TF-IDF × dos algoritmos con k=4; seis variaciones de k (2,6,8); cuatro variantes SVD (50,100); cuatro comparaciones de n-gramas/umbral; cuatro ajustes KMeans; cuatro ajustes aglomerativos. Tras observar concentración y grupos unitarios, se añadieron ocho contrastes train/dev de equilibrio. El plan distingue esa ampliación exploratoria: no se presenta como pre-registrada.

KMeans usa semilla 42 y compara init k-means++/random, n_init 5/10, max_iter 100/300/600. La configuración de referencia usa n_init=5 para limitar coste, frente a 10 del ejemplo docente. El aglomerativo compara average/complete y coseno/euclidiana; Ward se usa únicamente con euclidiana y SVD denso. Para los espacios dispersos se calculan distancias entre filas y el estimador recibe metric=precomputed, sin densificar todo el vocabulario. El espacio original se conserva para interpretar.

## Evaluación y estabilidad
Silhouette indica espacio y distancia por ensayo. KMeans minimiza distancias euclidianas; su silhouette usa coseno como el ejemplo docente. Ward usa silhouette euclidiano en SVD+L2. No comparar sus valores como si fueran la misma escala experimental. La estabilidad es ARI respecto al agrupamiento completo en tres submuestras train del 80% (semillas 11/22/33) con representación fija; para KMeans se añaden semillas 7/21 sobre train completo. Esto no evalúa estabilidad de toda la preparación del corpus.

KMeans asigna dev mediante predict nativo. El aglomerativo conserva sus etiquetas train; dev se asigna por el centroide medio train más cercano con la distancia indicada. Es una aproximación adicional y no reproduce el procedimiento jerárquico ni representa predict nativo. No se vuelve a ajustar sobre dev o test. Si todos los dev caen en un grupo, silhouette se registra vacío/no definido, no cero.

## Candidatos para revisión del paso 7
La revisión exploratoria combina silhouette dev con tamaño mínimo train de cinco, grupo máximo del 60% y estabilidad ARI de al menos .3. Estos umbrales son decisiones de revisión posteriores a la exploración, no una prueba de calidad semántica. Los grupos pueden recibir pocos o ningún pasaje dev porque se separó por libro. La selección final se realizará junto con el resto de evidencia en el paso 7.

| Algoritmo / ensayo | Configuración | Grupos train | Grupos dev | Silhouette train | Silhouette dev | ARI submuestreo |
|---|---|---|---|---:|---:|---:|
| KMeans / C005 | N0, TF-IDF, SVD=0, cosine | [47, 92, 55, 16] | [6, 10, 12, 17] | 0.0783 | 0.2563 | 0.4073 |
| Agglomerative / C042 | N0, TF-IDF, SVD=50, euclidean | [118, 17, 59, 16] | [14, 1, 13, 17] | 0.0993 | 0.4155 | 0.5330 |

Los mayores silhouette aislados no bastan: C027 tiene silhouette dev .6141, pero 152/210 train están en un grupo y dev ocupa solo dos de cuatro grupos; C044 llega a .6344 en dev con una aproximación que separa 194/16 train. Se conserva como diagnóstico, pero no se recomienda como agrupamiento equilibrado. C042 tiene un grupo dev con un solo pasaje: su contribución a silhouette es cero y la métrica necesita cautela.

## Interpretación de los candidatos
Las siguientes lecturas se apoyan en palabras, metadatos y fragmentos representativos. Son revisión asistida de evidencia, no validación humana independiente. Los IDs de cluster son arbitrarios y no se alinean automáticamente entre experimentos.

### C005, grupo 0 (47 pasajes)

Diez palabras: a, había, Gregorio, le, era, —, Ramsay, ella, Swann, si.

Pasajes: F0184 — La metamorfosis, F0005 — Al faro, F0275 — Por el Camino de Swann.

Grupo mixto de narración e interioridad. F0184 describe la experiencia corporal de Gregorio y F0005 los pensamientos del señor Ramsay. Los nombres Gregorio/Ramsay/Swann y formas funcionales pesan en el vocabulario; no basta para afirmar un tema único.

Obra más frecuente: al_faro-woolf_virginia (17.0%); autor más frecuente: Virginia Woolf (17.0%).

### C005, grupo 1 (92 pasajes)

Diez palabras: a, me, mi, !, ?, ¡, usted, yo, había, es.

Pasajes: F0122 — Hermann Hesse - El lobo estepario, F0061 — David Copperfield, F0059 — David Copperfield.

Grupo mixto con primera persona y conversación. F0122 contiene la disputa sobre el retrato de Goethe y F0061 una confesión familiar. Las formas me/mi/yo/usted sugieren voz y diálogo más que un motivo literario homogéneo.

Obra más frecuente: david_copperfield-charles_dickens (21.7%); autor más frecuente: Alejandro Dumas (22.8%).

### C005, grupo 2 (55 pasajes)

Diez palabras: —, a, ¡, !, ..., ¿, usted, ?, me, le.

Pasajes: F0232 — Madame Bovary, F0036 — Cumbres Borrascosas, F0227 — Madame Bovary.

Grupo mixto influido por diálogo y puntuación. F0232 combina malestar de Emma con una escena social; F0036 muestra un enfrentamiento verbal en Cumbres Borrascosas. No comparten necesariamente tema pese a su proximidad léxica.

Obra más frecuente: crimen_y_castigo-dostoyevski_fiodor (20.0%); autor más frecuente: Fiódor Dostoyevski (20.0%).

### C005, grupo 3 (16 pasajes)

Diez palabras: á, —, Vd., ó, me, Silver, páramo, Holmes, es, ?.

Pasajes: F0146 — El sabueso de los Baskerville, F0176 — La isla del tesoro, F0143 — El sabueso de los Baskerville.

Los 16 miembros proceden de El sabueso de los Baskerville y La isla del tesoro, ocho de cada obra. F0146 trata una pista y un retrato, mientras F0176 presenta a Silver y su loro. á/ó/Vd. y los nombres sugieren una influencia fuerte de edición/ortografía y obra, además de aventura o investigación.

Obra más frecuente: el_sabueso_de_los_baskerville-conan_doyle_arthur (50.0%); autor más frecuente: Arthur Conan Doyle (50.0%).

### C042, grupo 0 (118 pasajes)

Diez palabras: a, me, mi, !, había, usted, ?, —, le, ¡.

Pasajes: F0122 — Hermann Hesse - El lobo estepario, F0059 — David Copperfield, F0060 — David Copperfield.

Grupo amplio de 118 pasajes y 16 obras. F0122 y F0059 muestran conversación, conflicto y relato de experiencias, pero son escenas diferentes. El grupo reúne vocabulario narrativo general; no se etiqueta como un tema unitario.

Obra más frecuente: david_copperfield-charles_dickens (16.9%); autor más frecuente: Charles Dickens (16.9%).

### C042, grupo 1 (17 pasajes)

Diez palabras: a, D'Artagnan, Athos, -dijo, señor, os, Milady, cardenal, ?, !.

Pasajes: F0212 — Los tres mosqueteros, F0223 — Los tres mosqueteros, F0208 — Los tres mosqueteros.

Los 17 miembros son de Los tres mosqueteros. D’Artagnan, Athos, Milady y cardenal, junto con F0212 (advertencia sobre amenazas) y F0223 (consecuencias de la muerte de Buckingham), evidencian dominio de obra/personajes. No demuestra descubrimiento de un tema transversal.

Obra más frecuente: los_tres_mosqueteros-alejandro_dumas_padre (100.0%); autor más frecuente: Alejandro Dumas (100.0%).

### C042, grupo 2 (59 pasajes)

Diez palabras: —, a, ..., ¡, !, ¿, ?, :, me, le.

Pasajes: F0232 — Madame Bovary, F0227 — Madame Bovary, F0038 — Cumbres Borrascosas.

Grupo mixto de 59 pasajes de ocho obras. F0232 y F0227 proceden de Madame Bovary y muestran escena social y transacción comercial. Puntuación y formas comunes dominan las diez palabras; la cercanía estilística requiere más evidencia para convertirse en interpretación temática.

Obra más frecuente: madame_bovary-gustave_flaubert (16.9%); autor más frecuente: Gustave Flaubert (16.9%).

### C042, grupo 3 (16 pasajes)

Diez palabras: á, —, Vd., ó, me, Silver, páramo, Holmes, es, ?.

Pasajes: F0145 — El sabueso de los Baskerville, F0176 — La isla del tesoro, F0146 — El sabueso de los Baskerville.

Mismo conjunto de 16 pasajes de las dos obras que en C005/3. F0145 trata una pista de investigación y F0176 la conversación con Silver. Las formas editoriales antiguas y nombres vuelven a ser una explicación más sólida que una etiqueta temática general.

Obra más frecuente: el_sabueso_de_los_baskerville-conan_doyle_arthur (50.0%); autor más frecuente: Arthur Conan Doyle (50.0%).

## Balance y efectos de la representación
N0 conserva palabras funcionales y puntuación: ambos candidatos equilibrados conservan ese sesgo estilístico. N1/N2 ayudan a mostrar contenido, pero no garantizan grupos temáticos; con N2 Ward, por ejemplo, C040 separa dos grupos puros de obra (Los tres mosqueteros y Por el camino de Swann), un grupo grande mixto y otro de dos ediciones antiguas. No se concluye que una mayor limpieza siempre mejore el agrupamiento.

Las representaciones binarias/de frecuencia y TF-IDF se compararon con iguales k y umbrales en los primeros 18 ensayos. Cada valor debe leerse junto con tamaños y estabilidad. Los contrastes de unigramas+bigramas y vocabulario amplio se mantienen en la tabla completa, sin seleccionar por test. Los max_iter 100/300/600 no cambiaron el resultado de la referencia KMeans, que convergió en seis iteraciones; aumentar el límite por sí solo no mejora esos grupos.

Hay grupos unitarios en ensayos exploratorios: se reporta el único pasaje disponible y la excepción en summary.json. Nunca se duplica un pasaje para aparentar dos ejemplos. En los dos candidatos recomendados se entregan tres pasajes distintos por grupo, y diez palabras por grupo. Se conservan las configuraciones degeneradas como evidencia de limitación, no como modelos finales.

Los candidatos capitalizados en cluster_profiles.tsv son una heurística que incluye comienzos de oración y no identifica personajes con fiabilidad. character_cues.tsv contiene frecuencias documentales de diez nombres/indicios revisados en los candidatos; tampoco es NER ni una anotación temática. Las tablas por obra y autor permiten comprobar concentración sin usar esas columnas como características.

## Archivos y reproducción
- scripts/05_comparar_clustering.py y scripts/clustering_core.py: implementación.
- config/clustering_plan.json: ensayos, semilla y protocolo.
- resultados/clustering/experiments.tsv: métricas e hiperparámetros de los 48 ensayos.
- resultados/clustering/clustering_results.tsv: 12 240 asignaciones train/dev con tipo de asignación explícito.
- cluster_words.tsv, representative_passages.tsv: palabras y textos originales completos.
- cluster_profiles.tsv, metadata_contingency.tsv, character_cues.tsv: tamaños y confusores.
- modelos/clustering/: Pipelines completos y centroides auxiliares del aglomerativo.
- summary.json: limitaciones, candidatos, versiones y validaciones.

Desde la raíz: `.venv/Scripts/python.exe scripts/05_comparar_clustering.py`. Importar scripts/representaciones.py y scripts/clustering_core.py al cargar modelos con joblib desde otra ubicación. El Pipeline aglomerativo no tiene predict: cargar su archivo _approx.joblib para la regla adicional documentada. No ejecutar fit_predict con test.

Los resultados son exploratorios, con solo 23 obras train y cinco dev. La separación por libro plantea generalización a obras nuevas, y los errores editoriales heredados pueden ser señales fuertes de agrupamiento. No hay evidencia suficiente para declarar que los grupos sean géneros o temas literarios. Prueba queda pendiente para el paso 8.
