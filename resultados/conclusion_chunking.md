# Conclusión del experimento de chunking

Se compararon dos estrategias, **fixed-size** (256 tokens, solape 32) y **sentence-aware** (máx. 5 oraciones, solape de 1, tope de 250 tokens), con las mismas 10 consultas de `consultas/consultas_chunking.json`, en modo vectorial y en modo híbrido (vectorial + `$text` fusionados con RRF), con top-5. Las tablas completas están en `experimento_chunking.md`.

## Qué se midió

| Estrategia | Modo | Hit@5 | MRR | Precisión | Recall | Evidencia |
|---|---|---|---|---|---|---|
| fixed-size | vectorial | 0,900 | 0,583 | 0,460 | 0,850 | 0,817 |
| fixed-size | híbrida | 1,000 | 0,795 | 0,500 | 0,950 | 0,900 |
| sentence-aware | vectorial | 1,000 | 0,783 | 0,420 | 0,950 | 0,850 |
| sentence-aware | híbrida | 1,000 | 0,870 | 0,600 | 0,950 | 0,800 |

| Estrategia | Chunks | Tokens promedio | Caracteres promedio |
|---|---|---|---|
| fixed-size | 2.350 | 242,5 | 893,4 |
| sentence-aware | 3.715 | 174,5 | 638,7 |

`Evidencia` es la fracción de frases clave de la respuesta esperada que aparecen en el texto de los 5 chunks recuperados: mide si el corte conservó el dato, no solo si se encontró el documento.

## Lectura de los resultados

1. **El modo de búsqueda pesó más que la estrategia.** Pasar de vectorial a híbrida sube el MRR de fixed-size de 0,583 a 0,795 y el de sentence-aware de 0,783 a 0,870, y lleva el hit@5 de fixed-size de 0,9 a 1,0. La parte léxica ayuda con nombres propios y cifras (Cartagena, 1533, UNESCO).
2. **Entre estrategias, en modo híbrido, hay un compromiso.** Sentence-aware ordena mejor (MRR +0,075, precisión +0,10), pero fixed-size conserva mejor el dato dentro del chunk (evidencia 0,90 frente a 0,80). El recall es igual (0,95).
3. **Por tipo de pregunta.** En datos puntuales ambas aciertan el documento (hit 1,0) y fixed-size conserva algo más de evidencia (1,0 frente a 0,9). En explicación, fixed-size tuvo más evidencia (0,667 frente a 0,500 en híbrida), lo que contradice nuestra hipótesis de que sentence-aware ganaría ahí. En síntesis, sentence-aware fue más estable en modo vectorial (hit 1,0 frente a 0,5).
4. **Costo.** Sentence-aware genera un 58 % más de chunks (3.715 frente a 2.350), cada uno un 28 % más corto en tokens, así que hay más vectores que guardar e indexar; la latencia de búsqueda fue prácticamente igual (≈375 ms frente a ≈381 ms en híbrida).

## Conclusión

Para este dominio (artículos y guías narrativas de Wikipedia y Wikivoyage) recomendamos **sentence-aware con búsqueda híbrida** como configuración por defecto: ordena mejor los resultados y es más precisa con el mismo recall, y sus chunks nunca cortan una frase a la mitad, que es lo que el modelo de lenguaje necesita para citar. Es la que usa la API por defecto. Fixed-size sigue siendo una alternativa razonable si lo prioritario es que el dato llegue completo al contexto, porque en nuestras consultas conservó más evidencia, y es más barata de almacenar.

## Limitaciones

- Son 10 consultas: una diferencia de 0,1 equivale a una sola consulta, así que las diferencias entre estrategias son orientativas, no estadísticamente concluyentes.
- La precisión se calcula sobre chunks, y un documento relevante aporta varios chunks, por lo que los valores absolutos son bajos aunque el documento correcto siempre aparezca.
- Se midió la calidad de la **recuperación**. La calificación de 1 a 5 de las respuestas del LLM por estrategia que planeamos no se hizo, y queda como trabajo pendiente.
- Se descartó la tercera estrategia (semantic chunking) porque la ingesta con embeddings por oración era demasiado lenta para 286 documentos; el enunciado exige como mínimo dos.
