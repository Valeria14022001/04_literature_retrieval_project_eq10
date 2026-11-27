# Sensibilidad de test a las erratas de Sonata de estío

La versión derivada `fase_II_base_1.0_test_editorial_1` aplica 21 correcciones a F0288, F0290, F0291, F0292 y F0293. Conserva las variantes de edición y las lecturas dudosas, incluida «despegar» en F0291. La evaluación original permanece como referencia en `../evaluacion_test/`.

| Algoritmo | Ensayo | Métrica | Test original | Test corregido | Cambio |
|---|---|---|---:|---:|---:|
| K-Means | C005 | Silhouette coseno | 0,083278 | 0,083219 | −0,000059 |
| Aglomerativo | C042 | Silhouette euclídeo con asignación aproximada | 0,191249 | 0,190922 | −0,000327 |
| LDA | T013 | Perplejidad | 3.856,425 | 3.853,940 | −2,485 (−0,064 %) |
| NMF | T002 | Error de Frobenius | 6,176877 | 6,176861 | −0,000016 |

Se volvieron a tokenizar los cinco pasajes con N0 y N2, las políticas que usan los modelos elegidos. Se comprobó que el preprocesador reproducía los tokens originales de esos IDs. Se evaluaron los mismos 45 pasajes con sus vocabularios, transformaciones, modelos y centroides guardados. Los otros 40 pasajes conservaron sus asignaciones y pesos con tolerancia numérica de 1e-12. Los modelos y la selección conservaron sus huellas. No se ajustaron parámetros con test.

Las correcciones no cambiaron ninguna asignación de grupo ni el tema o componente dominante de ningún pasaje. El mayor cambio absoluto de un peso individual fue 0,008294 para LDA y 0,001993 para los factores crudos de NMF. El resultado indica sensibilidad baja a estas 21 erratas concretas en la partición evaluada.

## Archivos y reproducción

- `corpus/` contiene los dos TSV versionados, los 21 reemplazos por ID, los tokens corregidos y el manifiesto con huellas.
- `comparacion.tsv` contiene los valores sin redondear. `cambios_por_pasaje.tsv` muestra las diferencias por ID.
- `test_corregido/` contiene las métricas, las 90 asignaciones, los 270 pesos temáticos y la distribución por obra.
- Para reproducir en un directorio nuevo desde la raíz del proyecto, ejecutar `python -B scripts/08_sensibilidad_test.py --salida resultados/reproduccion_sensibilidad` con el entorno de modelado, spaCy 3.8.16 y es_core_news_sm 3.8.0.
