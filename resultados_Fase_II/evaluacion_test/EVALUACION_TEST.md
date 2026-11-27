# Evaluación final en test

Se evaluaron los cuatro modelos fijados en selección de desarrollo sobre 45 pasajes de cinco obras reservadas. Se aplicaron los Pipelines guardados, ajustados con train, y se verificaron las huellas de modelos, documentos y tokens. El ensayo del martes quedó fuera. Los 45 pasajes produjeron vectores utilizables para cada modelo. Los ID de grupo y tema empiezan en cero.

| Algoritmo | Ensayo | Métrica | Dev | Test | Tamaños en test |
|---|---|---|---:|---:|---|
| K-Means | C005 | Silhouette coseno en TF-IDF | 0,2563 | 0,0833 | 6 / 34 / 5 / 0 |
| Aglomerativo | C042 | Silhouette euclídeo en SVD 50 + L2, con asignación aproximada | 0,4155 | 0,1912 | 28 / 12 / 5 / 0 |
| LDA | T013 | Perplejidad con vocabulario fijo | 4.047,48 | 3.856,43 | 18 / 27 |
| NMF | T002 | Error de reconstrucción de Frobenius | 5,4106 | 6,1769 | 22 / 5 / 0 / 18 |

Los tamaños temáticos cuentan el componente de mayor peso por pasaje. Las métricas de dev contextualizan el resultado en otro conjunto de obras. Cada silhouette se interpreta en su propio espacio y distancia. La perplejidad y el error de Frobenius miden propiedades diferentes.

## Interpretación

- En ambos agrupamientos baja el silhouette y el grupo 3 queda vacío en test. El grupo 2 de cada modelo contiene cinco pasajes de Joyce. El grupo 1 de K-Means reúne 19 de los 20 pasajes de Dumas. El grupo 1 del aglomerativo contiene 12 pasajes, todos de Dumas. C042 asigna cada vector al centroide de train más próximo en el espacio SVD normalizado. Estas etiquetas son aproximadas.
- LDA cubre sus dos temas. El tema 0 domina los siete pasajes de Sonata de estío y seis de los ocho de Joyce. El tema 1 domina 18 de los 20 de Dumas y seis de los ocho de Kafka. Con el mismo vocabulario, la perplejidad observada baja al cambiar de corpus de evaluación. La distribución por obra limita las inferencias sobre generalización temática.
- En NMF, el componente 2 no domina ningún pasaje. El componente 3 domina 18 pasajes, todos de Dumas. El componente 1 domina cinco, todos de Joyce. El error de reconstrucción aumenta en test. Los factores se entregan en su escala original y también normalizados por fila para facilitar la lectura.
- La NMI externa con obra es 0,394 para K-Means, 0,414 para aglomerativo, 0,287 para LDA y 0,591 para NMF. En este conjunto hay un autor distinto por obra, por lo que las asociaciones por obra y por autor coinciden. Son diagnósticos descriptivos de concentración.

Por ejemplo, F0137 de El proceso tiene pesos LDA 0,322 / 0,678 y factores NMF normalizados 0,758 / 0,221 / 0,000 / 0,021. F0288 de Sonata de estío tiene pesos LDA 0,813 / 0,187 y factores NMF normalizados 0,859 / 0,032 / 0,017 / 0,092. Estos IDs también figuran en el registro de incidencias heredadas. Las cifras describen lo que los modelos devolvieron sobre la versión congelada. El cotejo editorial de las seis alertas de test sigue pendiente y se debe considerar al citar estos pasajes.

## Archivos

- clustering_results.tsv y topic_results.tsv contienen las 90 asignaciones y los 270 pesos de test. Los perfiles, palabras y pasajes representativos de train siguen en los directorios exploratorios y se enlazan por experiment_id.
- distribucion_por_obra.tsv cruza cada grupo o tema dominante con metadatos corregidos por book_id.
- metricas_test.tsv resume las métricas. evaluacion_test.json conserva valores completos, huellas y versiones.
- Desde la raíz del proyecto se puede reproducir en una carpeta nueva con python -B scripts/07_evaluar_test.py --salida resultados/reproduccion_test. Usar las versiones de requirements.txt.
