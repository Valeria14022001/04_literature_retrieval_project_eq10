# Progreso — Fase II

## Paso 1. Base independiente
- [x] Crear estructura de trabajo.
- [x] Copiar el corpus de 300 fragmentos con todos sus metadatos.
- [x] Preservar identificadores de fragmentos y obras.
- [x] Registrar versión y SHA-256 del corpus.
- [x] Documentar incidencias heredadas y ausencia de cambios nuevos.
- [x] Copiar íntegro el benchmark de fase I sin modificarlo.
- [x] Verificar igualdad de bytes mediante SHA-256 en todos los archivos copiados.

## Pendiente: pasos siguientes
- [x] 2. Preparar documents.tsv y particiones reproducibles.
- [x] 3. Implementar tres configuraciones de preprocesamiento.
- [x] 4. Construir representaciones y Pipelines sin filtración.
- [x] 5. Comparar K-Means y agrupamiento aglomerativo.
- [x] 6. Comparar LDA y NMF.
- [ ] 7. Registrar experimentos y seleccionar con desarrollo.
- [ ] 8. Evaluar en prueba y exportar resultados.
- [ ] 9. Ampliar la interfaz.
- [ ] 10. Preparar y verificar informe y entrega.

## Paso 2. Validaciones completadas
- [x] Comprobar IDs únicos, campos requeridos y textos no vacíos.
- [x] Generar train/dev/test reproducibles con semilla 0.
- [x] Agrupar por book_id y verificar disyunción de libros y fragmentos.
- [x] Registrar procedimiento, tamaños, libros y huellas en reporte_particiones.json.
- [x] Preservar todos los campos y valores originales en documents.tsv.
- [x] Repetir la generación y comprobar igualdad exacta de bytes.
- [x] Verificar que los archivos heredados incluidos mantienen sus huellas.

## Paso 3. Preprocesamiento
- [x] Implementar y documentar N0/N1/N2.
- [x] Inspeccionar ejemplos de train y frases sintéticas.
- [x] Revisar efectos sobre negaciones y vocabulario literario.
- [x] Definir conservación y marcado de documentos vacíos.
- [x] Registrar versiones, stopwords y huellas.
- [x] Verificar IDs, splits, tokens y equivalencia de N2 con fase I en muestras.

## Paso 4. Representaciones
- [x] Crear entorno independiente y registrar dependencias.
- [x] Guardar 36 Pipelines y 108 matrices.
- [x] Ajustar vocabulario e IDF exclusivamente con train.
- [x] Preservar tokens exactos y explorar n-gramas/umbrales.
- [x] Registrar dimensiones y vectores cero.
- [x] Verificar vocabulario, IDF, persistencia e integridad.

## Paso 5. Agrupamiento
- [x] Adaptar y conservar referencia docente.
- [x] Comparar ambos algoritmos, normalizaciones y representaciones.
- [x] Variar k, init, n_init, max_iter, linkage y metric con combinaciones válidas.
- [x] Comparar SVD y normalización con ajuste exclusivo en train.
- [x] Registrar silhouette, tamaños y estabilidad.
- [x] Exportar diez palabras por grupo y tres pasajes en candidatos; documentar grupos unitarios exploratorios.
- [x] Revisar mezcla de obras/autores y señales de personajes/edición.
- [x] Distinguir predict nativo de aproximación aglomerativa.
- [x] Verificar artefactos e integridad; mantener test reservado.

## Paso 6. Temas
- [x] Adaptar y conservar lda_pipeline.py del profesor.
- [x] Comparar LDA/conteos y NMF/TF-IDF, sin SVD ni etiquetas.
- [x] Explorar cantidad de temas, iteraciones, priors, aprendizaje, init y regularización.
- [x] Comparar normalización y umbrales con representaciones ajustadas solo en train.
- [x] Exportar diez palabras y tres pasajes por tema de cada ensayo válido.
- [x] Mostrar pesos de cinco pasajes dev seleccionados por regla fija.
- [x] Analizar interpretabilidad, redundancia, coherencia y dominio de obra/personajes.
- [x] Registrar perplejidad/error propio y ensayo degenerado sin comparar métricas distintas.
- [x] Verificar factores y artefactos; mantener test reservado.
