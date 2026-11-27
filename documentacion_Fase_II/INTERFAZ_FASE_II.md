# Interfaz de recuperación de la fase II

Ejecutar desde la raíz del proyecto con las dependencias de requirements.txt, spaCy 3.8.16 y es_core_news_sm 3.8.0.

```powershell
python -B scripts/09_recuperacion_fase_ii.py buscar --consulta "conde montecristo" --contenido titulo
python -B scripts/09_recuperacion_fase_ii.py inspeccionar
python -B scripts/09_recuperacion_fase_ii.py inspeccionar --ensayo C042 --texto-completo
python -B scripts/09_recuperacion_fase_ii.py inspeccionar --algoritmo NMF --todos
```

La consulta conserva el ranking por coseno de la fase I. Añade a cada resultado los grupos y los pesos temáticos usando el ID del fragmento. La consola, consulta.json e informe.html muestran esas anotaciones. rankings.tsv conserva su formato. La opción --salida permite elegir otra carpeta de exportación.

El comando inspeccionar muestra las configuraciones seleccionadas por defecto. También admite revisar cualquier ensayo por ID o listar los exploratorios con --todos. Las palabras y los pasajes representativos proceden de train. Los valores de test se muestran cuando el ensayo fue seleccionado. La sensibilidad editorial se identifica por separado.
