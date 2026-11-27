**Recuperación y análisis de pasajes literarios · Etapa II · Equipo 10**  
Juárez Ramírez Roxana Jimena y Reynoso Ortega Valeria

## 1. Abrir el paquete

Descargue y extraiga el ZIP en una carpeta nueva. Entre en la carpeta que contiene `requirements.txt`, `scripts/`, `datos/` y `resultados/`. Las rutas de esta guía parten de esa raíz. Abra el PDF `informes/informe_proyecto_faseII.pdf`. El informe describe la comparación de los cuatro algoritmos y contiene ejemplos por grupo o tema.

En el Explorador de archivos, escriba `powershell` en la barra de direcciones de la carpeta raíz y pulse Enter.

```powershell
Get-Location
python --version
```

Los comandos de esta guía usan nombres de carpetas de salida nuevos. Si alguno ya existe, elija otro nombre.

## 2. Inspeccionar los cuatro ensayos seleccionados

```powershell
python -B scripts/09_recuperacion_fase_ii.py inspeccionar
python -B scripts/09_recuperacion_fase_ii.py inspeccionar --ensayo C042 --texto-completo
```

El primer comando muestra C005 (K-Means), C042 (aglomerativo), T013 (LDA) y T002 (NMF), con sus configuraciones, métricas, palabras y pasajes representativos. El segundo permite leer los textos de C042 y comprobar la indicación de asignación aproximada por centroide de entrenamiento en desarrollo y prueba. La inspección consulta archivos guardados y puede ejecutarse antes de instalar las dependencias de búsqueda.

## 3. Probar la búsqueda y abrir el HTML

Use un entorno de Python con las dependencias fijadas en `requirements.txt`. La búsqueda requiere además spaCy 3.8.16 y el modelo español es_core_news_sm 3.8.0. En un entorno nuevo, ejecute:

```powershell
python -m pip install -r requirements.txt "spacy==3.8.16"
python -m pip install "https://github.com/explosion/spacy-models/releases/download/es_core_news_sm-3.8.0/es_core_news_sm-3.8.0-py3-none-any.whl"
python -B scripts/09_recuperacion_fase_ii.py buscar --consulta "conde montecristo" --contenido titulo --salida resultados/revision_profesor
Invoke-Item -LiteralPath 'resultados/revision_profesor/informe.html'
```

El HTML muestra diez resultados y permite desplegar el texto completo. Busque **F0090**. Debe mostrar el grupo 1 de C005, el grupo 0 aproximado de C042, pesos LDA de aproximadamente 0,1818 y 0,8182 y cuatro factores NMF. El mismo directorio contiene `consulta.json` con las anotaciones y `rankings.tsv` con el ranking por coseno.

## 4. Revisar el corpus y los ensayos

Para abrir un TSV en Excel, use **Datos → Desde texto/CSV**, codificación UTF-8 y separador de tabulación.

| Archivo | Comprobación |
|---|---|
| `datos/procesados/documents.tsv` y `documentacion/reporte_particiones.json` | 300 IDs únicos. Train contiene 210 pasajes de 23 obras, dev 45 de cinco y test 45 de cinco. Cada book_id pertenece a una sola partición. |
| `documentacion/metadatos_corregidos_por_obra.tsv` | Metadatos de las 33 obras para interpretación. El campo text es la entrada de los modelos. |
| `resultados/experimentos.tsv` y `documentacion/SELECCION_DEV.md` | 80 ensayos. Filtre selected=yes para encontrar las cuatro configuraciones elegidas con dev. Las métricas finales de test aparecen en esas filas. |
| `config/clustering_plan.json` y `config/temas_plan.json` | Configuraciones e hiperparámetros de los ensayos registrados. |
| `resultados/clustering_results.tsv` y `resultados/topic_results.tsv` | 600 asignaciones y 1.800 pesos para los modelos elegidos, con cobertura de train, dev y test. |

Para revisar una decisión, compare **T013 con T005**. Ambos comparten vocabulario y pasajes de desarrollo. T013 obtuvo una perplejidad de 4.047,48 frente a 6.339,98 y sus dos temas dominaron pasajes en dev. Para revisar el manejo de fallos, busque **T031**, el ensayo NMF con componentes colapsados.

## 5. Contrastar resultados e interpretación

Abra `resultados/evaluacion_test/metricas_test.tsv`.

| Ensayo | Métrica | Test | Tamaños por grupo o componente dominante |
|---|---|---:|---|
| C005 | Silhouette coseno | 0,0833 | 6 / 34 / 5 / 0 |
| C042 | Silhouette euclídeo con asignación aproximada | 0,1912 | 28 / 12 / 5 / 0 |
| T013 | Perplejidad | 3.856,43 | 18 / 27 |
| T002 | Error de reconstrucción de Frobenius | 6,1769 | 22 / 5 / 0 / 18 |

Los silhouettes usan espacios y distancias diferentes. Los pesos LDA son proporciones. Los pesos NMF son factores y el archivo incluye su normalización por fila.

- En `resultados/clustering/cluster_words.tsv` y `resultados/clustering/representative_passages.tsv`, filtre **C005, grupo 3**. Los pasajes de *El sabueso de los Baskerville* y *La isla del tesoro* ejemplifican el efecto de la ortografía editorial antigua.
- En `resultados/temas/topic_words.tsv` y `resultados/temas/representative_passages.tsv`, filtre **T002, componente 3**. Sus representantes de train proceden de *Los tres mosqueteros*. En `resultados/evaluacion_test/distribucion_por_obra.tsv`, verifique que ese componente domina 18 pasajes de *El conde de Montecristo* en test. La concentración por obra limita la lectura como tema transversal.
- Abra `resultados/sensibilidad_test_editorial/comparacion.tsv` para cotejar la prueba con cinco pasajes corregidos de *Sonata de estío*. El informe usa la evaluación original como principal y presenta la corrección como análisis de sensibilidad. Ningún pasaje cambió de grupo ni de componente dominante.

## 6. Reproducir la evaluación final

Con el entorno preparado, ejecute desde la raíz:

```powershell
python -B scripts/07_evaluar_test.py --salida resultados/reproduccion_profesor

Compare-Object `
    (Get-Content -LiteralPath 'resultados/evaluacion_test/metricas_test.tsv') `
    (Get-Content -LiteralPath 'resultados/reproduccion_profesor/metricas_test.tsv')
```

Una salida vacía de Compare-Object indica que la comparación no encontró líneas diferentes. Si hay diferencias en los últimos decimales, coteje los valores a la precisión de la tabla, los 45 pasajes por modelo y los tamaños. El script carga los modelos guardados y verifica sus huellas. La exploración completa se regenera en una copia de trabajo. Los scripts de comparación usan los ejemplos docentes incluidos y escriben en rutas fijas. Véase README.md para el orden de ejecución.