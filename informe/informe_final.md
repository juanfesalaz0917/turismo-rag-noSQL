# TurismoRAG · Sistema RAG NoSQL con MongoDB

**Informe final · Entrega 2** · Bases de Datos No Relacionales, Universidad de Caldas (2026-2)
**Integrantes:** Juan Felipe Salazar Grajales · Julián Alejandro Burgos Suárez
**Repositorio:** https://github.com/juanfesalaz0917/turismo-rag-noSQL

---

## 1. Resumen

TurismoRAG responde preguntas sobre destinos turísticos (70 % de Colombia, 30 % del mundo) a partir de artículos y guías de Wikipedia y Wikivoyage. Combina datos estructurados (ciudades, lugares, eventos) con búsqueda semántica sobre texto e imágenes, y un LLM gratuito que redacta la respuesta citando sus fuentes.

Lo que quedó funcionando: dataset de 286 documentos y 110 imágenes, ingesta con dos estrategias de chunking, búsqueda vectorial e híbrida con filtros dentro del índice vectorial, búsqueda de imágenes y multimodal con CLIP, API REST con FastAPI, RAG con Groq, historial de consultas, consultas analíticas con `$lookup` y `$group`, un experimento comparativo de chunking y una evaluación de las respuestas del LLM por estrategia con las métricas de RAGAS (faithfulness, answer relevancy y context recall), calculadas con un LLM juez. Lo que no quedó: la librería `ragas` como tal (implementamos sus métricas con un juez propio), triggers (opcionales) y la tercera estrategia de chunking (semantic). Las razones están en las secciones 6 y 10.

## 2. Arquitectura técnica

```
 Wikipedia / Wikivoyage / Commons
            │  scripts/construir_dataset.py  (+ construir_datos_sinteticos.py)
            ▼
   data/*.json ──cargar_dataset.py──►  MongoDB Atlas (M0, 8.0)
                                        ├─ ciudades, lugares, eventos, documentos, imagenes
   embeber_imagenes.py (CLIP 512)  ───► │  imagenes.embedding  ── idx_vector_imagenes
   ingestar_chunks.py                   ├─ chunks (fixed-size | sentence-aware)
     chunking + MiniLM (384)  ────────► │  chunks.embedding    ── idx_vector_chunks
                                        └─ usuarios, consultas, evaluaciones
                                                ▲
   Cliente ──► FastAPI ──► Recuperador (vectorial | híbrida RRF) ──► Groq (LLM)
```

| Capa | Tecnología |
|---|---|
| Base de datos | MongoDB Atlas M0 (también `mongodb-atlas-local` en Docker) |
| Embeddings de texto | `all-MiniLM-L6-v2` (384 dimensiones, coseno) |
| Embeddings de imagen | `clip-ViT-B-32` (512 dimensiones), mismo espacio para texto e imagen |
| API | Python 3.11 + FastAPI + Pydantic (documentación en `/docs`) |
| LLM | Groq, `openai/gpt-oss-20b` (el `llama-3.1-8b-instant` del enunciado ya no está disponible en cuentas gratuitas) |
| LLM juez (evaluación) | Groq, `openai/gpt-oss-120b`: un modelo distinto y más grande que el generador, para que no se califique a sí mismo |
| Entorno | Docker Compose (MongoDB, API y JupyterLab) y notebook ejecutable |

**Recuperación.** `$vectorSearch` y `$text` no pueden ir en el mismo pipeline, así que la búsqueda híbrida ejecuta las dos y fusiona las listas en Python con Reciprocal Rank Fusion (`1 / (60 + posición)`). Los filtros (estrategia, idioma, fecha, ciudad, tipo de documento) se aplican **dentro** del índice vectorial.

**Prompt.** El contexto se numera `[1]`, `[2]`… con el título de cada fuente; el LLM debe responder solo con esos fragmentos y citar el número. Si no se recuperó nada, no se llama al LLM y se responde que no hay información suficiente.

### Endpoints

| Endpoint | Función |
|---|---|
| `POST /search` | Búsqueda vectorial o híbrida de chunks con filtros |
| `POST /rag` | Recupera contexto y genera la respuesta con el LLM |
| `POST /search/imagenes`, `/search/imagenes/subir` | Texto→imagen e imagen→imagen (por id o subiendo un archivo) |
| `POST /search/multimodal` | Texto→texto e imagen en una sola llamada |
| `POST /usuarios`, `GET /usuarios/{id}/historial` | Usuarios y sus últimas 20 consultas |
| `GET /ciudades/{id}/resumen`, `/analitica/precios`, `/eventos` | Analítica con el Aggregation Framework |
| `GET /health`, `/ready` | Estado de la API y de MongoDB |

## 3. Modelo de datos NoSQL

Nueve colecciones con validación `$jsonSchema` estricta (`strict` + `error`); los esquemas viven en un solo archivo (`schemas.py`) que usan el script de inicialización, el notebook y las pruebas.

| Colección | Estrategia | Por qué |
|---|---|---|
| `ciudades` | Indicadores **embebidos y acotados** (máx. 30) | Se leen siempre con la ciudad y crecen poco |
| `lugares` | **Polimórfica**, referenciada a la ciudad | Hotel, restaurante y atracción exigen campos distintos |
| `eventos` | Referenciada a la ciudad | Se consultan por rango de fechas |
| `documentos` | Metadatos embebidos; imágenes referenciadas | `metadatos` cambia según el tipo (artículo: `categoria`; guía: `entidad`, `publico_objetivo`) |
| `imagenes` | Guarda la ruta del archivo, no el binario | El vector CLIP y las etiquetas viven en el documento |
| `chunks` | Referenciada al documento, con campos de filtro **duplicados** | `$vectorSearch` solo filtra por campos del propio chunk |
| `usuarios` | Últimas 20 consultas **embebidas** | Una sola lectura para mostrar el historial reciente |
| `consultas` | Historial completo, referenciado al usuario | Crece sin límite: no cabe embebido |
| `evaluaciones` | Referenciada a la consulta | Puntajes de cada respuesta (faithfulness, answer relevancy, context recall, exactitud) y el detalle del juez; se une a `consultas` con `$lookup` |

**Dónde está la variabilidad dentro de una misma colección** (el punto que la revisión de la Entrega 1 pidió demostrar):

- `lugares` valida con `oneOf`: un hotel exige `estrellas` y `precio_promedio`; un restaurante exige `tipo_comida` y `precio_promedio`; un museo no exige ninguno. Con los datos cargados hay 12 hoteles, 10 restaurantes y 64 atracciones conviviendo en la colección, cada uno con sus propios campos.
- `documentos.metadatos` es un objeto cuya forma depende de `tipo`.
- El índice parcial `idx_hoteles_estrellas` solo indexa los documentos con `tipo: "hotel"`.

**Índices.** Los obligatorios: `{fecha: 1, idioma: 1}` y texto sobre `contenido_texto` en `documentos`, y vectoriales sobre `chunks.embedding` e `imagenes.embedding`. Más los de acceso: ciudad+tipo+precio, hoteles por estrellas (parcial), eventos por ciudad y fecha, 2dsphere en ubicaciones, y uno único `{doc_id, estrategia_chunking, chunk_index}` en `chunks` que evita duplicados al repetir la ingesta. `indexes.py` es la única definición y el script de inicialización elimina cualquier índice que no esté ahí. En Atlas M0 solo se permiten 3 índices de búsqueda; usamos 2.

## 4. Dataset

| | Cantidad | Mínimo del enunciado |
|---|---|---|
| Documentos | 286 (149 en español, 137 en inglés; 250 artículos y 36 guías) | 100 |
| Imágenes con embedding CLIP | 110 (licencias CC, con autor y atribución) | 50 |
| Ciudades | 34 | |
| Lugares | 64 de Wikipedia + 22 sintéticos | |
| Eventos | 10 sintéticos | |

Los textos y fotos vienen de Wikipedia, Wikivoyage y Wikimedia Commons; las licencias quedan guardadas en cada documento. Los hoteles, restaurantes y eventos son **sintéticos** (nombres ficticios, campo `origen: "sintetico"`), porque esas fuentes no traen precios ni estrellas. Todas las cargas pasan por el validador (0 rechazados en la carga de Wikipedia; los sintéticos se validan en las pruebas y se cargan con `scripts/cargar_dataset.py`).

Limitaciones del dataset: no hay documentos de tipo `noticia` (el esquema los admite, pero el corpus es de artículos y guías), y 264 de 286 documentos tienen fecha de 2026 (la fecha de captura), por lo que los filtros por fecha discriminan poco.

## 5. Pipeline de ingesta

1. **Chunking.** Solo se divide `contenido_texto` de `documentos`. Los tokens se cuentan con el tokenizador del propio modelo, porque `all-MiniLM-L6-v2` lee como máximo 256 piezas (254 útiles), y un chunk más largo se truncaría en silencio. El validador rechaza chunks con más de 256 tokens.
2. **Embeddings** normalizados en lotes.
3. **Almacenamiento** de un documento por chunk con `doc_id`, `chunk_index`, `estrategia_chunking`, `parametros`, `chunk_texto`, `num_tokens`, `embedding`, `modelo`, `fecha_ingesta` y copia de `idioma`, `fecha`, `id_ciudad` y `tipo_documento`.
4. La ingesta es idempotente: reemplaza los chunks de cada documento y estrategia.

## 6. Experimento de chunking

**Estrategias y parámetros.**

| Estrategia | Parámetros |
|---|---|
| Fixed-size | 256 tokens, solapamiento de 32 |
| Sentence-aware | máx. 5 oraciones, solapamiento de 1 oración, tope de 250 tokens |

Se descartó **semantic chunking**: calcular embeddings por oración hacía la ingesta demasiado lenta para 286 documentos. El enunciado exige como mínimo dos estrategias, y el criterio de evaluación se cumple con las dos implementadas.

**Diseño.** Diez consultas textuales con respuesta esperada (`consultas/consultas_chunking.json`): 5 de dato puntual, 3 de explicación y 2 de síntesis, una de ellas en inglés. Se ejecutaron con ambas estrategias y en modo vectorial e híbrido, con top-5. Las consultas estructuradas o multimodales de la Entrega 1 se movieron a la demostración, porque no dependen del chunking.

**Chunks generados.**

| Estrategia | Chunks | Tokens promedio | Caracteres promedio |
|---|---|---|---|
| Fixed-size | 2.350 | 242,5 | 893,4 |
| Sentence-aware | 3.715 | 174,5 | 638,7 |

**Calidad de recuperación** (promedio de las 10 consultas):

| Estrategia | Modo | Hit@5 | MRR | Precisión | Recall | Evidencia | Latencia |
|---|---|---|---|---|---|---|---|
| Fixed-size | vectorial | 0,900 | 0,583 | 0,460 | 0,850 | 0,817 | 264 ms |
| Fixed-size | híbrida | 1,000 | 0,795 | 0,500 | 0,950 | 0,900 | 375 ms |
| Sentence-aware | vectorial | 1,000 | 0,783 | 0,420 | 0,950 | 0,850 | 272 ms |
| Sentence-aware | híbrida | 1,000 | 0,870 | 0,600 | 0,950 | 0,800 | 381 ms |

**Interpretación.**

- El **modo de búsqueda pesó más que la estrategia**: pasar a híbrida mejora el MRR de ambas y elimina el único fallo de hit@5 de fixed-size. La parte léxica ayuda con nombres propios y cifras.
- Entre estrategias hay un **compromiso**: sentence-aware ordena mejor (MRR +0,075, precisión +0,10) y fixed-size conserva más del dato dentro del chunk (evidencia 0,90 frente a 0,80).
- Nuestra hipótesis era que sentence-aware ganaría en preguntas de explicación; **no se cumplió** en evidencia (0,50 frente a 0,67 de fixed-size). Sí se cumplió en el ranking y en síntesis en modo vectorial.
- Sentence-aware cuesta un 58 % más de chunks (más vectores que guardar e indexar) con una latencia prácticamente igual.

**Conclusión.** Para este dominio de textos narrativos recomendamos **sentence-aware con búsqueda híbrida** como configuración por defecto (es la de la API): mejor ranking y precisión con el mismo recall, y sin cortar frases a la mitad. Fixed-size es una alternativa válida si el dato debe llegar completo al contexto y se quiere un índice más pequeño. La conclusión completa y sus limitaciones están en `resultados/conclusion_chunking.md`.

**Limitaciones.** Con 10 consultas, 0,1 equivale a una consulta: las diferencias son orientativas. La precisión se mide por chunk, así que sus valores absolutos son bajos aunque el documento correcto siempre aparezca. Al repetir el experimento dentro del notebook (sección 16), la precisión de sentence-aware en modo híbrido dio 0,580 en lugar de 0,600 por un empate en el ranking; las latencias absolutas dependen de la máquina (en el notebook, con el modelo ya cargado, rondan 10 a 14 ms), así que solo son comparables dentro de una misma ejecución. Estas métricas miden la **recuperación**; la calidad de las respuestas se mide en el apartado siguiente.

### Calidad de las respuestas del LLM por estrategia

En lugar de la calificación manual de 1 a 5 que habíamos planeado, medimos las respuestas con las métricas de RAGAS. Para cada una de las 10 consultas y cada estrategia se recupera el top-5 en modo híbrido, el generador (`gpt-oss-20b`) responde con el mismo prompt de `POST /rag` y un **LLM juez** (`gpt-oss-120b`) califica la respuesta frente al contexto y a la `respuesta_esperada` (`scripts/evaluar_llm.py`, `src/turismorag/evaluacion_llm.py`).

| Métrica | Qué mide | Cómo se calcula |
|---|---|---|
| Faithfulness | Si la respuesta se apoya solo en el contexto | El juez divide la respuesta en afirmaciones y marca cuáles respalda el contexto: soportadas / total |
| Answer relevancy | Si contesta lo que se preguntó | Calificación del juez en la escala 0; 0,25; 0,5; 0,75; 1 |
| Context recall | Si el contexto traía lo necesario | Datos clave de la respuesta esperada presentes en el contexto / total |
| Exactitud | Si la respuesta dice lo que debía decir | Datos clave de la respuesta esperada presentes en la respuesta / total |

No usamos la librería `ragas` porque está pensada para OpenAI y depende de muchos paquetes; el juez devuelve el detalle (cada afirmación y cada dato clave) y las fracciones se calculan en Python, así que cada puntaje se puede revisar. Cada respuesta quedó en `consultas` y sus puntajes en `evaluaciones` (20 documentos).

| Estrategia | Faithfulness | Answer relevancy | Context recall | Exactitud | Latencia (recuperación + LLM) |
|---|---|---|---|---|---|
| Fixed-size | 0,855 | 0,825 | 0,758 | 0,550 | 1,32 s |
| Sentence-aware | **0,993** | **0,875** | **0,875** | **0,658** | 1,18 s |

| Tipo de pregunta | Estrategia | Faithfulness | Context recall | Exactitud |
|---|---|---|---|---|
| Dato puntual (5) | Fixed-size | 1,000 | 1,000 | 0,700 |
| Dato puntual (5) | Sentence-aware | 1,000 | 1,000 | 0,700 |
| Explicación (3) | Fixed-size | 0,583 | 0,472 | 0,333 |
| Explicación (3) | Sentence-aware | 1,000 | 0,750 | 0,583 |
| Síntesis (2) | Fixed-size | 0,898 | 0,583 | 0,500 |
| Síntesis (2) | Sentence-aware | 0,965 | 0,750 | 0,666 |

**Interpretación.**

- **Sentence-aware produce mejores respuestas en las cuatro métricas**, y la diferencia está en las preguntas de explicación y síntesis; en las de dato puntual ambas empatan. Es coherente con la recuperación: su mejor MRR y precisión hacen que el LLM reciba los chunks correctos primero y con menos relleno.
- Esto **matiza el compromiso anterior**: fixed-size conservaba más evidencia dentro del chunk (0,90 frente a 0,80), pero esa ventaja no se tradujo en mejores respuestas. En Q02 (murallas de Cartagena) el contexto de fixed-size traía 2 de los 3 datos esperados y aun así el LLM contestó que los fragmentos no lo mencionaban: lo más probable es que el corte por tokens deje el dato separado del tema. Esa afirmación falsa sobre el contexto es la que baja su faithfulness.
- **La exactitud es la métrica más baja con ambas estrategias**: el LLM suele responder bien pero incompleto (Q05 con fixed-size no dice que el Valle de Cocora está en Salento; Q07 con sentence-aware omite el año 2003).
- **En síntesis el límite es la recuperación, no el LLM**: en Q10 (qué hacer en el Eje Cafetero) el top-5 de ninguna estrategia trae el Parque del Café, el Valle de Cocora ni los termales (context recall 0,33 y 0,50).
- **Q08, la consulta en inglés, tiene exactitud 0 con ambas estrategias por un problema del generador**: responde en español aunque el prompt pide contestar en el idioma de la pregunta, y omite los dos datos esperados aunque el contexto los contenía.

Esta evaluación **refuerza la conclusión** del experimento: sentence-aware con búsqueda híbrida es la mejor configuración también para la respuesta final.

**Limitaciones de la evaluación.** Es una sola corrida de 10 preguntas y el generador no es determinista (temperatura 0,2): en una corrida de prueba anterior, Q02 con sentence-aware también falló. Una respuesta distinta mueve el promedio 0,1, así que diferencias pequeñas como la de answer relevancy (0,875 frente a 0,825) no son concluyentes. El juez también es un LLM y puede equivocarse; por eso su detalle queda guardado en `evaluaciones.detalle`.

## 7. Resultados y evaluación del sistema

**Demostración de consultas** (`resultados/demo.md`, ejecutadas contra la API):

| Id | Modalidad | Consulta | Resultado |
|---|---|---|---|
| D1 | texto→texto (RAG) | "¿Qué es el Metrocable de Medellín y qué cambió para los barrios de ladera?" | Respuesta con citas [1] y [5]; fuentes de "Metrocable de Medellín" y "San Javier" |
| D2 | texto→texto con filtro | "What does the Gold Museum in Bogotá exhibit?" (`idioma=en`) | Los 3 chunks vienen de "Gold Museum, Bogotá" |
| D3 | texto→imagen | "tall wax palm trees in green mountains" | Primera: Valle de Cocora (similitud 0,663) |
| D4 | imagen→imagen | Foto del Valle de Cocora | Ciudad Perdida, Farallones de Cali y Sierra Nevada (0,92 a 0,90); la propia foto no se devuelve |
| D5 | multimodal | "Carnaval de Barranquilla" | Tres fragmentos del carnaval y su foto entre las tres imágenes |

En D5 la foto del carnaval quedó tercera: CLIP rinde peor con consultas cortas y en español, y por eso la consulta de D3 está en inglés.

**Pruebas.**

- 175 pruebas unitarias sin MongoDB, que pasan (esquemas, chunking, ingesta, recuperación, RAG, imágenes, API, agregaciones, historial y evaluación de respuestas, con LLM y juez falsos).
- 36 casos de validadores contra MongoDB real, que pasan en el notebook.
- El notebook ejecuta, además de la configuración y la ingesta, el experimento de chunking con sus métricas (sección 16), la evaluación de las respuestas del LLM (17), las consultas analíticas con `$lookup` y `$group` (18), el historial de consultas de punta a punta a través de la API (19) y la demostración D1–D5 con el resto de los endpoints (20).
- `scripts/probar_api.py` contra la API real: 63 de 63 comprobaciones en su última ejecución (códigos 404, 413, 415, 422, 502 y 503 incluidos). `/search` tuvo una mediana de 328 ms; una respuesta de `/rag` tardó unos 1,7 a 1,9 s.

**Casos obligatorios del enunciado (§7).** Búsqueda semántica y filtros híbridos (idioma, tipo, rango de fechas) cubiertos por `/search`; multimodal por `/search/multimodal`; RAG complejo por `/rag` (consulta Q10 del experimento); comparativo de chunking por el experimento, que guarda los documentos recuperados por cada estrategia en `resultados/experimento_chunking.json`. El caso "artículos en inglés sobre tecnología publicados en 2024" no tiene sentido temático en un corpus turístico: lo adaptamos a filtros de idioma y fecha sobre el corpus propio.

**Evaluación con RAGAS (nota extra).** Implementamos sus tres métricas (faithfulness, answer relevancy y context recall) con un LLM juez y guardamos los puntajes en `evaluaciones` (sección 6). No usamos la librería `ragas` y evaluamos 20 respuestas (10 preguntas × 2 estrategias), no un conjunto mayor.

**No realizado.** No hay triggers de Atlas.

## 8. Comparación con el enfoque relacional

La revisión de la Entrega 1 preguntó qué aporta el modelo documental frente a PostgreSQL con pgvector. Nuestra respuesta, con lo que sí vimos:

| Aspecto | MongoDB (lo que hicimos) | PostgreSQL + pgvector |
|---|---|---|
| Entidades con campos distintos en una colección | `oneOf` en el validador; un hotel y un museo conviven sin columnas vacías | Una tabla por tipo, o una tabla ancha con columnas nulas, o `jsonb` sin validación declarativa por tipo |
| Metadatos que cambian por tipo de documento | Objeto `metadatos` libre | `jsonb` también lo permite |
| Búsqueda vectorial con filtros | `$vectorSearch` filtra dentro del índice por campos del propio documento | `WHERE` + índice HNSW; los filtros pueden unir tablas |
| Cambios de esquema | Se agrega un campo sin migración | `ALTER TABLE` y migración |
| Consultas analíticas con uniones | `$lookup` funciona, pero es más verboso | `JOIN` y `GROUP BY` son más naturales y más rápidos de escribir |
| Integridad referencial | Solo por convención (no hay claves foráneas) | Claves foráneas y transacciones multitabla |
| Duplicación | Copiamos `idioma`, `fecha`, `id_ciudad` y `tipo_documento` en cada chunk | Se normaliza y se une |

Honestamente, **PostgreSQL con `jsonb` y pgvector habría resuelto buena parte de este proyecto**, y habría sido mejor para las preguntas analíticas (ciudades por indicador, hoteles por precio). Lo que MongoDB aporta aquí de forma más directa es el esquema flexible validado por tipo dentro de una misma colección, la búsqueda vectorial integrada con filtros en el mismo motor y la ausencia de migraciones mientras el modelo cambiaba (nos pasó en la Entrega 1). El costo es la duplicación controlada de campos y unas uniones más pobres.

## 9. Lecciones aprendidas

1. **Un token no es una palabra.** Contar con el tokenizador del modelo evita truncar chunks en silencio; nuestro tope inicial de 600 tokens para sentence-aware era un error de la Entrega 1.
2. **`$vectorSearch` filtra solo por campos del propio documento.** Por eso duplicamos metadatos en los chunks y el validador los exige: un chunk sin `idioma` nunca aparecería al filtrar.
3. **`$vectorSearch` y `$text` no se combinan en un pipeline.** La búsqueda híbrida requiere dos consultas y una fusión (RRF), lo que además evita comparar puntajes de escalas distintas.
4. **Una sola fuente de verdad** para esquemas e índices (`schemas.py`, `indexes.py`) eliminó los desajustes entre documento, notebook y script que la revisión de la Entrega 1 señaló.
5. **Los modelos de LLM gratuitos cambian:** el de ejemplo del enunciado ya no estaba disponible. Dejamos el modelo en una variable de entorno. Un modelo con razonamiento puede agotar `max_tokens` pensando y devolver una respuesta vacía: lo detectamos y lo reportamos como error claro.
6. **Medir antes de afirmar.** Nuestra hipótesis del experimento fue parcialmente refutada por los datos; la conclusión se escribió con lo que midimos, no con lo que esperábamos.
7. **Los datos de Wikipedia no alcanzan para demostrar un modelo polimórfico:** hubo que generar hoteles, restaurantes y eventos sintéticos.
8. **Recuperar bien no garantiza responder bien.** Fixed-size conservaba más evidencia en sus chunks, pero dio peores respuestas: medir solo la recuperación habría llevado a una conclusión incompleta.
9. **Un LLM juez necesita un formato verificable.** Pedirle un número suelto da puntajes que no se pueden revisar; pedirle la lista de afirmaciones y datos clave permite calcular las métricas y encontrar errores (así detectamos que el generador responde en español a preguntas en inglés).

## 10. Recomendaciones y trabajo pendiente

- **Ampliar la evaluación de respuestas**: más preguntas y varias corridas por pregunta para promediar la variación del generador, y contrastar el juez con una calificación manual sobre una muestra.
- **Hacer que el generador respete el idioma de la pregunta** (Q08): reforzar la instrucción en el prompt o indicar el idioma de forma explícita en el mensaje del usuario.
- **Mejorar la recuperación en preguntas de síntesis** (Q10): aumentar `k` o recuperar varios chunks por documento distinto para cubrir más fuentes.
- Probar un **modelo de embeddings multilingüe de 384 dimensiones** (`paraphrase-multilingual-MiniLM-L12-v2`): el corpus es mitad español y MiniLM está entrenado sobre todo en inglés. La variable `EMBEDDING_MODEL` ya lo permite.
- Agregar **noticias reales fechadas** al corpus para que los filtros de fecha y el tipo `noticia` tengan datos.
- Reintroducir **semantic chunking** con una implementación por lotes si se dispone de más tiempo de cómputo.
- Añadir un reranking con un modelo cruzado si la precisión por chunk se vuelve un problema.

## Anexo: cómo reproducir

```bash
docker compose up -d --build
docker compose run --rm jupyter python scripts/init_db.py
python scripts/construir_datos_sinteticos.py
docker compose run --rm jupyter python scripts/cargar_dataset.py
docker compose run --rm jupyter python scripts/ingestar_chunks.py
docker compose run --rm jupyter python scripts/experimento_chunking.py
docker compose run --rm jupyter python scripts/evaluar_llm.py      # necesita GROQ_API_KEY en .env
docker compose run --rm jupyter python scripts/demo.py
```
