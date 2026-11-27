# Verificación del corpus de fase II

11 de noviembre de 2026 · Equipo 10

## Verificaciones realizadas

- El corpus original coincide con el SHA-256 congelado. Los 300 IDs son únicos y documents.tsv conserva los valores de todos los campos originales.
- Las 33 obras están repartidas por libro en 23/5/5 obras y 210/45/45 pasajes. Ninguna obra ni fragmento aparece en dos conjuntos. Las listas de libros coinciden con el reporte de particiones.
- En las 108 matrices se verificó el orden de los IDs, el conjunto, el número de filas y las columnas del vocabulario. Las marcas de vector cero coinciden. Total de vectores cero: 0.
- Los 3 archivos del benchmark coinciden con las huellas del manifiesto heredado.
- Las 255 asignaciones de MARTES_K01 corresponden a IDs de train y dev.

| Manifiesto | Archivos comprobados | Diferencias |
|---|---:|---|
| Base y archivos heredados | 49 | Ninguna |
| Representaciones | 288 | Ninguna |
| Agrupamiento | 89 | Ninguna tras restaurar el script |
| Tópicos | 138 | Ninguna |

El archivo scripts/05_comparar_clustering.py estaba vacío en la carpeta de avances. Se restauró desde el proyecto original y se comprobó que su SHA-256 coincide con el manifiesto de agrupamiento. Las salidas y modelos existentes conservaron sus huellas.

## Metadatos preparados

La tabla auxiliar metadatos_analisis_obras.json se cruza por book_id. Conserva la autoría y el idioma heredados, añade autor canónico e idioma original bibliográfico y distingue los 25 títulos traducidos de los 8 originalmente en español.

El archivo de origen contiene 27 grafías de autor. Tras unificar Ramón/Ramon del Valle-Inclán quedan 26 autores titulares. Dumas aporta 46 pasajes de tres obras (15,3 %). La coautoría de Lloyd Osbourne se registra por separado. Traductor y edición quedan sin verificar. El manifiesto heredado permite identificar el EPUB por nombre y huella.

## Cotejo del equipo

Lean los pasajes que van a citar y empiecen por las alertas que coinciden con ejemplos representativos. Comparen cada fragmento con el TXT de su obra en referencias/fase_I/datos/fuentes_epub. Si el TXT conserva el defecto o deja dudas, cotejen una edición identificable. Registren el ID, la fuente y el dictamen. Si el defecto confirmado exige corregir el texto, registren el motivo y la nueva versión y regeneren las salidas afectadas.

La lista contiene 27 reparaciones parciales o cotejos pendientes y 15 causas técnicas resueltas que quedaron por reevaluar. La prioridad cruza esos casos con MARTES_K01 y los ensayos de referencia del plan de cierre. Revisen los pasajes de test después de seleccionar con dev.

### Primera prioridad. Alertas en ejemplos guardados (16)

| ID | Conjunto | Obra | Estado heredado y detalle | Ensayo |
|---|---|---|---|---|
| F0018 | dev | Candido o el optimismo | Causa técnica resuelta, falta reevaluar. Capitular L recuperada; nota editorial Byng separada del cuerpo. | MARTES_K01 |
| F0020 | dev | Candido o el optimismo | Causa técnica resuelta, falta reevaluar. Capitular recuperada; widget de idiomas separado. | MARTES_K01 |
| F0044 | train | Cumbres Borrascosas | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | C006 |
| F0121 | train | Hermann Hesse - El lobo estepario | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | T023 |
| F0122 | train | Hermann Hesse - El lobo estepario | Causa técnica resuelta, falta reevaluar. Encabezados y paginación intercalados retirados. | C005, C012, C040, C042, C047, C048, MARTES_K01, T023 |
| F0127 | train | Hermann Hesse - El lobo estepario | Causa técnica resuelta, falta reevaluar. Encabezados y paginación intercalados retirados. | T015 |
| F0131 | train | El principito | Reparación parcial. La repetición y las expresiones dudosas ya están en el EPUB. No se suprime un bloque por conjetura. | T015 |
| F0141 | train | El sabueso de los Baskerville | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | T006, T014, T016, T029 |
| F0143 | train | El sabueso de los Baskerville | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | C005, C006, C011, C012, C040, C047, C048, MARTES_K01, T006, T014, T016, T029 |
| F0145 | train | El sabueso de los Baskerville | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | C040, C042, C047, C048 |
| F0146 | train | El sabueso de los Baskerville | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | C005, C006, C011, C012, C040, C042, C047, C048, MARTES_K01, T006, T013, T014, T016, T029 |
| F0147 | train | El sabueso de los Baskerville | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | MARTES_K01, T013 |
| F0221 | train | Los tres mosqueteros | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | T005 |
| F0296 | train | Sonata de primavera | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | T005, T015 |
| F0297 | train | Sonata de primavera | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | T005, T013 |
| F0300 | train | Sonata de primavera | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | T005, T013 |

### Otras alertas de entrenamiento y desarrollo (20)

| ID | Conjunto | Obra | Estado heredado y detalle | Ensayo |
|---|---|---|---|---|
| F0013 | dev | Candido o el optimismo | Causa técnica resuelta, falta reevaluar. Capitular M recuperada; widget de idiomas separado. | Sin coincidencia |
| F0045 | train | Cumbres Borrascosas | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0058 | train | David Copperfield | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0078 | train | Drácula | Causa técnica resuelta, falta reevaluar. Marcado h3 escapado retirado; título del diario preservado. | Sin coincidencia |
| F0080 | train | Drácula | Causa técnica resuelta, falta reevaluar. Marcado h3 escapado retirado; títulos de diario preservados. | Sin coincidencia |
| F0082 | train | Drácula | Causa técnica resuelta, falta reevaluar. Marcado h3 escapado retirado; títulos y separación de diarios preservados. | Sin coincidencia |
| F0083 | train | Drácula | Causa técnica resuelta, falta reevaluar. Marcado h3 escapado retirado; título y separación de diarios preservados. | Sin coincidencia |
| F0085 | train | Drácula | Causa técnica resuelta, falta reevaluar. Marcado h3 escapado retirado; título y separación de diarios preservados. | Sin coincidencia |
| F0087 | train | Drácula | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0120 | train | Hermann Hesse - El lobo estepario | Causa técnica resuelta, falta reevaluar. Encabezados y paginación intercalados retirados. | Sin coincidencia |
| F0123 | train | Hermann Hesse - El lobo estepario | Causa técnica resuelta, falta reevaluar. Encabezados y paginación intercalados retirados; procedencia recuperada. | Sin coincidencia |
| F0124 | train | Hermann Hesse - El lobo estepario | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0125 | train | Hermann Hesse - El lobo estepario | Reparación parcial. Se retiraron encabezados y se conservan bloques y título del poema; la distribución completa de versos exige otra fuente verificable. | Sin coincidencia |
| F0126 | train | Hermann Hesse - El lobo estepario | Causa técnica resuelta, falta reevaluar. Encabezados y paginación intercalados retirados; procedencia recuperada. | Sin coincidencia |
| F0140 | train | El sabueso de los Baskerville | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0142 | train | El sabueso de los Baskerville | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0144 | train | El sabueso de los Baskerville | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0302 | dev | Los pazos de Ulloa | Causa técnica resuelta, falta reevaluar. Preliminar autobiográfico sustituido por ficción de la misma obra con nuevo ID. | Sin coincidencia |
| F0216 | train | Los tres mosqueteros | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0218 | train | Los tres mosqueteros | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |

### Alertas de prueba para revisar después de seleccionar (6)

| ID | Conjunto | Obra | Estado heredado y detalle | Ensayo |
|---|---|---|---|---|
| F0137 | test | El proceso | Causa técnica resuelta, falta reevaluar. Recuperada la oración que continuaba después de la inicial K. | Sin coincidencia |
| F0288 | test | Sonata de estío | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0290 | test | Sonata de estío | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0291 | test | Sonata de estío | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0292 | test | Sonata de estío | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
| F0293 | test | Sonata de estío | Reparación parcial. Se recuperó estructura y/o límites, pero el EPUB conserva anomalías de edición o la estructura no permite resolver todo el defecto señalado. | Sin coincidencia |
