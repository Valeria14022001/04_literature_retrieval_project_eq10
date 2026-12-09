# Recuperación y Modelado Temático Semántico de Pasajes Literarios · Fase III

**Equipo 10:** Juárez Ramírez Roxana Jimena y Reynoso Ortega Valeria  

---

## 1. Descripción general

La Fase III integra recuperación semántica densa (Tarea A) y modelado temático semántico con BERTopic (Tarea B) sobre el corpus congelado de 300 pasajes literarios en español (`datos/literature_raw_corpus.tsv`, 33 obras), comparando rigurosamente ambos pipelines contra las líneas base de Fase I (`texto_1_frecuencia` como mejor configuración léxica real y `texto_1_tfidf` como referencia secundaria) y Fase II (`LDA T013` y `NMF T002`).

Todos los artefactos originales de Fase I y Fase II permanecen intactos; la Fase III opera en un directorio y entorno virtual dedicados (`fase_III/`).

---

## 2. Estructura de `fase_III/`

```text
fase_III/
├── README.md
├── requirements_faseIII.txt
├── config/
│   ├── fase_iii_config.json          # Parámetros centralizados y semillas (seed=42)
│   └── nombres_temas.json            # Etiquetas temáticas manuales tras inspección de pasajes
├── scripts/
│   ├── 01_recuperacion_semantica.py  # Tarea A: chunking, embeddings E5, coseno, evaluación Fase I
│   ├── 02_modelado_tematico_bertopic.py # Tarea B: BERTopic BT01/BT02, C_v, NPMI, diversidad, outliers
│   ├── 03_visualizaciones.py         # Figuras académicas 300 DPI (recuperación y BERTopic)
│   ├── 04_interfaz_fase_iii.py       # Interfaz CLI integrada (léxico / semántico / pasaje / comparar)
│   └── 05_generar_pdf_informe.py     # Compilación reproducible del informe PDF en español
├── datos/
│   ├── corpus_embeddings.npy         # Matriz cacheada (300 × 384, float32, norma L2)
│   ├── query_embeddings.npy          # Matriz cacheada (15 × 384, float32, norma L2)
│   ├── corpus_ids.tsv                # Correspondencia exacta de índices y fragment_id
│   └── embeddings_metadata.json      # Trazabilidad: checkpoint, hashes, tiempos y chunking
├── modelos/
│   ├── bertopic_BT01/                # Modelo BERTopic BT01 (min_cluster_size=10)
│   └── bertopic_BT02/                # Modelo BERTopic BT02 (min_cluster_size=20)
├── resultados/
│   ├── recuperacion_semantica/
│   │   ├── embeddings_rankings.tsv   # Requerido: Top-10 por consulta
│   │   ├── embeddings_metricas.tsv   # Métricas por consulta y nivel de dificultad
│   │   └── error_analysis.json       # Evidencia detallada por consulta para análisis de errores
│   ├── modelado_tematico/
│   │   ├── bertopic_experiments.tsv  # Requerido: configuración BT01 y BT02
│   │   ├── topic_assignments.tsv     # Requerido: asignaciones documento-tema (incluye -1)
│   │   ├── topic_representations.tsv # Requerido: 10 palabras (" | ") + nombre manual (LDA, NMF, BT01, BT02)
│   │   ├── topic_profiles.tsv        # Tamaños y concentración por obra/autor
│   │   ├── representative_passages.tsv # Top-5 pasajes por tema ordenados por centroide
│   │   ├── topic_word_scores.tsv     # Pesos c-TF-IDF por palabra y tema
│   │   ├── umap_2d_coords.tsv        # Coordenadas UMAP 2D para mapa de documentos
│   │   └── bertopic_summary.json     # Diagnóstico completo de elegibilidad, métricas y versiones
│   ├── comparaciones/
│   │   ├── retrieval_comparison.tsv  # Requerido: comparación por consulta (Stage I best vs Embeddings)
│   │   ├── retrieval_averages.tsv    # Requerido: promedios globales y por dificultad (1/2/3)
│   │   └── topic_comparison.tsv      # Requerido: LDA, NMF, BT01 y BT02
│   └── visualizaciones/              # Gráficos PNG de 300 DPI
├── informes/
│   ├── auditoria_proyecto.md         # Auditoría inicial del repositorio heredado
│   ├── informe_fase_III.md           # Informe técnico completo en español (fuente Markdown)
│   ├── informe_proyecto_faseIII.pdf  # Requerido: informe técnico en PDF con tablas y figuras
│   └── guia_defensa_fase_III.md      # Guía de defensa oral y preguntas técnicas
└── logs/                             # Registros de ejecución de cada pipeline
```

---

## 3. Instalación y reproducibilidad

Ejecutar desde la raíz del repositorio (`04_literature_retrieval_project_eq10/`) en Windows PowerShell:

```powershell
# 1. Crear entorno virtual aislado para Fase III (sin alterar .venv de Fases I/II)
python -m venv fase_III/.venv_faseIII

# 2. Instalar PyTorch CPU y dependencias exactas
.\fase_III\.venv_faseIII\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\fase_III\.venv_faseIII\Scripts\python.exe -m pip install -r fase_III/requirements_faseIII.txt
```

### Reproducción completa del flujo experimental

```powershell
# Prueba rápida (10 pasajes, 2 consultas)
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/01_recuperacion_semantica.py --smoke-test

# Tarea A: Recuperación semántica (reutiliza caché si existe; usar --forzar-recalculo para regenerar)
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/01_recuperacion_semantica.py

# Tarea B: BERTopic (BT01 y BT02) y comparación contra Fase II (LDA T013 y NMF T002)
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/02_modelado_tematico_bertopic.py

# Visualizaciones (BT02 principal y BT01 complementario)
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/03_visualizaciones.py --modelo-bt BT02
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/03_visualizaciones.py --modelo-bt BT01

# Compilar informe PDF
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/05_generar_pdf_informe.py
```

---

## 4. Uso de la interfaz CLI integrada

```powershell
# Recuperación semántica Top-10 anotada con temas BERTopic
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/04_interfaz_fase_iii.py buscar --consulta "Una práctica religiosa influye en la conducta de los personajes" --modo semantico --modelo-temas BT02

# Comparación directa Fase I (texto_1_frecuencia) vs Fase III (embeddings)
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/04_interfaz_fase_iii.py buscar --consulta "La subsistencia de una persona depende de la ayuda material de otras" --modo comparar --modelo-temas BT02

# Inspección de un pasaje específico (tema BERTopic, nombre manual, palabras clave y Fase II)
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/04_interfaz_fase_iii.py pasaje --id F0264

# Mostrar tablas comparativas oficiales de recuperación y modelado temático
.\fase_III\.venv_faseIII\Scripts\python.exe fase_III/scripts/04_interfaz_fase_iii.py comparar
```

---

## 5. Modelo, semillas y hardware registrados

- **Checkpoint de embeddings:** `intfloat/multilingual-e5-small` (384 dimensiones, `max_seq_length=512`, prefijos `query: ` / `passage: `, chunking 450/90 tokens con media ponderada y norma L2).
- **Semilla global fija:** `42` (Python, NumPy, PyTorch, UMAP, MDS).
- **Hardware observado:** Windows 11, CPU de 16 núcleos lógicos (sin GPU dedicada), 16.38 GB RAM, Python 3.14.3.
- **Tiempos observados:** Tarea A (1,441 chunks + 15 consultas en CPU) = `126.33 s`; Tarea B (`BT01` + `BT02` + coherencia `C_v`/NPMI sobre 300 pasajes) = `12.47 s`.
