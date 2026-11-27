# Representaciones y Pipelines — paso 4

Se construyeron 36 configuraciones: 3 normalizaciones × 2 rangos de n-gramas × 2 políticas de vocabulario × 3 representaciones. Cada configuración produce matrices train/dev/test con índices de fila e IDs.

| Factor | Valores |
|---|---|
| Normalización | N0, N1, N2 |
| N-gramas | unigramas (1,1); unigramas más bigramas (1,2) |
| Vocabulario amplio | min_df=1; max_df=1.0 |
| Vocabulario filtrado | min_df=2; max_df=0.95 |
| Representación | binaria, frecuencia, TF-IDF |

## Implementación y controles
El Pipeline decodifica tokens_json y usa CountVectorizer con tokenizador identidad, lowercase=False, stop_words=None y token_pattern=None. No se repite la normalización; se conserva puntuación y capitalización de N0. Se guarda el espacio original de palabras en features.tsv. TF-IDF añade TfidfTransformer con IDF suavizado y norma L2. No se usa SVD ni trigramas en esta fase.

fit_transform se llama exclusivamente sobre los 210 documentos train. Dev y test solo reciben transform. La exploración es una cuadrícula fijada de antemano; no se seleccionó una configuración utilizando test. La comparación de desempeño se hará en los pasos 5–7 con desarrollo.

Se contrastaron los vocabularios con frecuencias documentales calculadas independientemente sobre train, los IDF con log((1+n_train)/(1+df_train))+1, y la ausencia de mutaciones tras transformar dev/test. Se verificaron no negatividad, valores finitos, matrices binarias/conteos y recuperación de Pipelines con joblib. Corpus, benchmark y documentos originales permanecen intactos.

## Compatibilidad
Clustering puede usar las tres representaciones. LDA utilizará únicamente frecuencia (conteos enteros). NMF utilizará TF-IDF no negativo. Los modelos aún no se han entrenado. No comparar como equivalentes las escalas binarias, conteos y TF-IDF; registrar espacio y distancia en las métricas posteriores.

## Vectores cero
Se conservan todas las filas y se marca is_zero en cada archivo de IDs. No se asigna artificialmente grupo o tema a un vector cero: los futuros modelos deberán excluir esos vectores del ajuste/puntuación correspondiente y marcar su asignación como no disponible. Para comparaciones directas usar un conjunto común de documentos válidos y registrar cobertura; no cambiar split. Los diagnósticos de test son controles técnicos, no criterios de selección.

## Archivos y reproducción
- config/representaciones.json: configuraciones, usos, controles y huellas.
- datos/procesados/representaciones/<id>/: matrices NPZ, IDs por partición y vocabulario.
- modelos/representaciones/<id>.joblib: Pipeline ajustado con train.
- resultados/experimentos/representaciones.tsv: comparación técnica de dimensiones, nnz y ceros; aún no incluye métricas de aprendizaje.
- requirements.txt y documentacion/entorno_vectorizacion.json: dependencias fijadas y entorno utilizado.

Ejecutar desde la raíz con `.venv/Scripts/python.exe scripts/04_vectorizar.py`. El entorno .venv es independiente, sin acceso a paquetes del entorno de fase I. Las salidas se regeneran en las mismas rutas: versionarlas antes de cambiar datos, políticas o versiones. Para cargar Pipelines desde otro programa añadir scripts a sys.path e importar representaciones antes de joblib.load; el módulo define las funciones serializadas. Transformar nuevos tokens como cadenas JSON, no como texto ya unido.

El entorno actual contiene las dependencias de paso 4. La regeneración del paso 3 requiere además spaCy y su modelo en las versiones documentadas allí.

## Resumen técnico

- N0: entre 10378 y 147232 características; 0 vectores cero acumulados entre configuraciones y particiones.

- N1: entre 9283 y 108531 características; 0 vectores cero acumulados entre configuraciones y particiones.

- N2: entre 6980 y 110109 características; 0 vectores cero acumulados entre configuraciones y particiones.
