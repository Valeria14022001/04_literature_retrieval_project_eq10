# Recuperación y análisis de pasajes literarios · Etapa II

Equipo 10. El informe académico está en `informes/informe_proyecto_faseII.pdf`. Para revisar la entrega, empiece por `Guia_revision_profesor_Fase_II.md`. La consigna está en `Proyecto_04_Pasajes_Etapa_II.pdf`.

## Corpus y método

El corpus congelado reúne 300 pasajes en español de 33 obras. Se separó por obra en 210 pasajes de entrenamiento, 45 de desarrollo y 45 de prueba (semilla 0). Los modelos usan el texto. Los metadatos se consultan para interpretar agrupaciones y temas. Se evaluaron N0, N1 y N2, representaciones binarias, conteos y TF-IDF según el algoritmo, y variantes de vocabulario y n-gramas. El ajuste se hizo con train. Los ensayos estocásticos usan semilla 42.

Se registraron 80 ensayos. La selección con dev fijó K-Means C005, aglomerativo C042, LDA T013 y NMF T002. C042 asigna pasajes fuera de train mediante el centroide de entrenamiento más cercano. NMF entrega factores crudos y valores normalizados por fila para lectura. El test original es la evaluación principal. La versión editorial de Sonata de estío se evalúa como sensibilidad con los mismos modelos.

## Archivos principales

| Ruta | Contenido |
|---|---|
| datos/originales/ y datos/procesados/documents.tsv | Corpus congelado y corpus con splits. |
| datos/procesados/preprocesamiento/ | Tokens que usan los modelos y su evaluación. |
| resultados/experimentos.tsv | Registro completo y marca de selección. |
| resultados/clustering_results.tsv y resultados/topic_results.tsv | Resultados de los modelos elegidos en los tres conjuntos. |
| resultados/clustering/ y resultados/temas/ | Palabras, pasajes, perfiles y evidencia exploratoria. |
| resultados/evaluacion_test/ y resultados/sensibilidad_test_editorial/ | Evaluación final, resultados por obra y comparación editorial. |
| documentacion/ | Particiones, selección, metadatos, cotejo y manifiestos. |
| config/ y modelos/ | Configuraciones, transformadores y modelos finales. |
| referencias/ | Benchmark congelado, índice y código de recuperación de fase I, fuentes y ejemplos docentes. |

## Uso desde la raíz del paquete

La inspección se puede ejecutar con Python antes de instalar dependencias. Para usar la búsqueda o reevaluar, prepare un entorno con las versiones de `requirements.txt`. La búsqueda y el preprocesamiento requieren spaCy 3.8.16 y es_core_news_sm 3.8.0. La guía del profesor incluye los comandos de instalación.

    python -B scripts/09_recuperacion_fase_ii.py inspeccionar
    python -B scripts/09_recuperacion_fase_ii.py buscar --consulta "conde montecristo" --contenido titulo --salida resultados/revision_profesor
    python -B scripts/07_evaluar_test.py --salida resultados/reproduccion_profesor

Use rutas nuevas de salida. Para el análisis de sensibilidad se usa `08_sensibilidad_test.py`. La búsqueda reutiliza el ranking léxico de fase I y consulta los TSV por fragment_id.

## Secuencia del código y alcance de reproducción

- 02 y 03 preparan el corpus con splits y aplican las políticas de tokens.
- 04 ajusta y exporta las representaciones. Los pasos 05 y 06 efectúan las comparaciones por tarea. Sus auxiliares 05b y 06b documentan y verifican esas corridas.
- 07 y 08 aplican los modelos guardados para test y sensibilidad. 09 abre la interfaz e inspecciona resultados.
- Los archivos de exploración describen el estado de su corrida histórica. Para las decisiones finales consulte `documentacion/SELECCION_DEV.md` y `resultados/experimentos.tsv`.
- La revisión normal se hace con los resultados entregados. Se omitieron modelos y factores exploratorios regenerables. Si se necesita ejecutar 05b o 06b desde cero, primero regenere la corrida 05 o 06 correspondiente en una copia de trabajo. Los scripts exploratorios escriben en rutas fijas. Los manifiestos históricos de clustering y temas describen el conjunto de artefactos de aquellas corridas, incluidos algunos omitidos en esta entrega. La reevaluación final verifica sus modelos contra las huellas históricas.

## Límites

El muestreo por cuotas y zonas, la escasez de obras por split y las diferencias de estilo, ortografía y traducción condicionan los resultados. Las interpretaciones se apoyan en palabras, pasajes y cruces por obra. Los silhouettes de los dos modelos usan espacios distintos. La perplejidad LDA y el error NMF tienen escalas diferentes.
