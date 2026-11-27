# Incidencias y decisiones de la base

## Decisión inicial
Se utiliza exactamente el corpus de la entrega final de fase I. No hay correcciones, exclusiones, ampliaciones ni renumeraciones en este paso. Las sustituciones históricas F0197/F0198 por F0301/F0302 ya pertenecen a la v2 heredada; no son cambios de fase II.

## Calidad del corpus
- La auditoría heredada registra 300 fragmentos, 33 obras y 27 autores; longitud de 731 a 1483 palabras, media 1074.92. Hay 17 pasajes por encima del objetivo de 1300 palabras, conservados para evitar cortes.
- No se detectaron pares exactos o similares con los umbrales de la auditoría. Esto no descarta toda repetición interna ni errores de edición.
- El seguimiento histórico abarca 42 casos graves: 15 causas técnicas resueltas o sustituidas y 27 reparaciones parciales o cotejos pendientes. Resolver una causa técnica no equivale a aprobación narrativa de la versión nueva.
- Las evaluaciones narrativas conservadas corresponden a la v1 y fueron asistidas por IA; no deben presentarse como evaluación humana de la v2.
- Persisten posibles errores de OCR, edición y límites. Los metadatos heredados no constituyen validación bibliográfica exhaustiva.
- Se incluyen los 33 TXT estructurados para cotejo; los EPUB originales no forman parte de esta copia de referencia.

## Benchmark heredado
Se copia íntegra la carpeta benchmark, con consultas, qrels, evidencias y referencias disponibles. Tiene 15 consultas y 190 juicios asistidos por IA, con validación humana pendiente. Los pares ausentes son no juzgados aunque en fase I se computaran como cero. No representa anotación exhaustiva ni etiquetas supervisadas para fase II.

## Trazabilidad
El manifiesto registra SHA-256 y tamaño de cada archivo copiado. La copia del corpus es idéntica byte por byte y conserva todas sus columnas. La comprobación inicial contrastó origen y destino sin modificar la entrega de fase I. Las correcciones futuras deberán registrar ID, motivo, evidencia, contenido o huella anterior/nueva e impacto sobre derivados.

Evidencias: `referencias/fase_I/auditoria/`, `referencias/fase_I/informes/Informe_PS1.pdf` y documentación original conservada.
