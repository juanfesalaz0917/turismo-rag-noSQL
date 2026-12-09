# TurismoRAG · Sistema RAG NoSQL con MongoDB

Proyecto final de **Bases de Datos No Relacionales** (Universidad de Caldas, 2026-2).

Plataforma de información turística y urbana de Colombia que combina datos estructurados (ciudades, lugares, eventos e indicadores) con búsqueda semántica sobre noticias, guías y artículos. Usa MongoDB, Atlas Vector Search y un pipeline RAG con un LLM gratuito.

**Integrantes:** Juan Felipe Salazar Grajales · Julián Alejandro Burgos Suárez

## Estado

| Entrega | Contenido | Estado |
|---|---|---|
| 1 · Diseño y configuración | Esquema, validadores, índices, entorno y plan de chunking | Corregida según la revisión |
| 2 · Implementación RAG | Dataset, ingesta con chunking, API, LLM y experimento | Implementada; informe en `informe/informe_final.md` |

## Estructura

```
.
├── docker-compose.yml          MongoDB Atlas Local + JupyterLab
├── Dockerfile                  imagen de Python 3.11 con las dependencias
├── .env.example                variables de entorno (copiar como .env)
├── requirements.txt
├── src/turismorag/
│   ├── config.py               conexión (modo local o atlas), sin credenciales en el código
│   ├── chunking.py             fixed-size y sentence-aware
│   ├── embeddings.py           all-MiniLM-L6-v2 (384 dim)
│   ├── ingesta.py              carga de JSON y generación de chunks
│   ├── retrieval.py            $vectorSearch, búsqueda híbrida (RRF) y filtros
│   ├── llm.py                  cliente de Groq
│   ├── rag.py                  prompt con el contexto recuperado
│   ├── schemas.py              validadores $jsonSchema de las 9 colecciones
│   ├── indexes.py              índices normales y vectoriales
│   ├── db_init.py              crear colecciones, sincronizar índices, índices vectoriales
│   └── casos_prueba.py         36 casos de prueba de los validadores
├── src/turismorag/api/         API FastAPI: main.py (endpoints) y modelos.py (entradas y salidas)
├── scripts/
│   ├── init_db.py              inicializa la base de datos
│   ├── cargar_datos.py         carga un JSON en una colección (con validación)
│   ├── ingestar_chunks.py      chunking + embeddings -> colección chunks
│   └── verificar_validaciones.py
├── notebooks/TurismoRAG_Init.ipynb
├── esquema/ejemplos/           un documento de ejemplo por colección (Extended JSON)
├── consultas/consultas_chunking.json   10 consultas del experimento con respuesta esperada
└── tests/                      pruebas que no necesitan MongoDB
```

## Modelo de datos

| Colección | Contenido | Estrategia |
|---|---|---|
| `ciudades` | Ciudad + indicadores de los últimos 5 años | Embebido acotado |
| `lugares` | Hoteles, restaurantes y atracciones (**polimórfica**, validada con `oneOf`) | Referenciado a ciudad |
| `eventos` | Festivales y eventos | Referenciado |
| `documentos` | Noticias, guías, artículos y reportes (corpus del RAG) | Metadatos embebidos, imágenes referenciadas |
| `imagenes` | Ruta, metadatos y embedding CLIP (512) | Referenciado |
| `chunks` | Fragmentos con embedding (384) y `estrategia_chunking` | Referenciado al documento |
| `usuarios` | Perfil + últimas 20 consultas | Embebido acotado |
| `consultas` / `evaluaciones` | Historial completo y métricas RAGAS | Referenciado |

## Puesta en marcha con Docker (recomendado)

Requisito: [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/juanfesalaz0917/turismo-rag-noSQL.git
cd turismo-rag-noSQL
cp .env.example .env          # en Windows: copy .env.example .env  (y cambiar la clave)
docker compose up -d --build
```

1. Inicializar la base de datos y probar los validadores:
   ```bash
   docker compose run --rm jupyter python scripts/init_db.py
   docker compose run --rm jupyter python scripts/verificar_validaciones.py
   ```
2. Abrir JupyterLab en http://localhost:8888 (token: el valor de `JUPYTER_TOKEN`, por defecto `turismorag`) y ejecutar `notebooks/TurismoRAG_Init.ipynb`.
3. Opcional: conectar MongoDB Compass a `mongodb://admin:<clave>@localhost:27017/?directConnection=true`.

Para apagar: `docker compose down`. Los datos se conservan en volúmenes de Docker. Para borrarlos: `docker compose down -v`.

> La primera vez, MongoDB Atlas Local tarda en arrancar el motor de búsqueda. Los scripts esperan y reintentan solos.
>
> El usuario y la clave de MongoDB se fijan la primera vez que se crea el volumen. Si después se cambian en `.env`, hay que borrar los volúmenes con `docker compose down -v`.
>
> Si la etiqueta `8.0` de la imagen no está disponible, usar `ATLAS_LOCAL_TAG=latest` en `.env`.

## Usar el cluster de Atlas (M0) en la nube

En `.env` (sin espacios alrededor del `=`):

```
MONGO_MODO=atlas
MONGO_USER=<usuario de Database Access>
MONGO_PASSWORD=<su clave>
MONGO_CLUSTER=turismorag.xxxxx.mongodb.net     # solo el host, de Connect → Drivers
MONGO_URI=                                     # vacío
```

Después:

```bash
docker compose run --rm jupyter python scripts/probar_conexion.py
docker compose run --rm jupyter python scripts/init_db.py --limpiar-antiguas
docker compose run --rm jupyter python scripts/verificar_validaciones.py
```

- `probar_conexion.py` solo verifica el acceso y no modifica nada.
- `--limpiar-antiguas` borra las 12 colecciones de la Entrega 1 (`Noticias`, `Hoteles`, `Usuarios`…). Pide confirmación.

En **Google Colab**, crear los secretos `MONGO_MODO`, `MONGO_USER`, `MONGO_PASSWORD` y `MONGO_CLUSTER` (o `MONGO_URI`) y abrir el notebook.

## Carga de datos e ingesta de chunks

```bash
# 1. Cargar el dataset (JSON en Extended JSON, como esquema/ejemplos/)
docker compose run --rm jupyter python scripts/cargar_datos.py documentos data/documentos.json

# 2. Chunking + embeddings con las dos estrategias (la 1.ª vez descarga el modelo, ~90 MB)
docker compose run --rm jupyter python scripts/ingestar_chunks.py
docker compose run --rm jupyter python scripts/ingestar_chunks.py --estrategias fixed-size sentence-aware
```

| Estrategia | Parámetros por defecto |
|---|---|
| `fixed-size` | 256 tokens, solapamiento de 32 |
| `sentence-aware` | máximo 5 oraciones, solapamiento de 1 (tope de 250 tokens) |

Los tokens son los del tokenizador del modelo, así que `num_tokens` coincide con lo que el modelo ve.
El script es idempotente y al final imprime la cantidad de chunks y la longitud promedio por estrategia.

## API

```bash
docker compose up -d api          # http://localhost:8000/docs
```

Para `/rag` hace falta una clave gratuita de Groq (https://console.groq.com/keys) en `.env`:
`GROQ_API_KEY=...`. `/search` funciona sin ella. La primera petición tarda porque carga el
modelo de embeddings. Antes hay que haber cargado los datos y generado los chunks (ver arriba)
y los índices vectoriales deben estar en `READY`.

| Endpoint | Descripción |
|---|---|
| `GET /health` | Comprueba que la API está arriba |
| `POST /search` | Búsqueda `vectorial` o `hibrida` (vectorial + texto, fusionadas con RRF) |
| `POST /rag` | Recupera el contexto, lo mete en el prompt y devuelve la respuesta del LLM con sus fuentes |

```bash
curl -X POST localhost:8000/search -H "Content-Type: application/json" -d '{
  "consulta": "esculturas de Botero en Medellín",
  "estrategia_chunking": "sentence-aware",
  "modo": "hibrida", "k": 5,
  "filtros": {"idioma": "es", "fecha_desde": "2024-01-01"}
}'

curl -X POST localhost:8000/rag -H "Content-Type: application/json" -d '{
  "pregunta": "¿Qué puedo ver en el centro de Medellín?", "estrategia_chunking": "fixed-size"
}'
```

Códigos de error: `422` petición inválida, `502` falló el LLM, `503` MongoDB, el índice vectorial o la `GROQ_API_KEY` no están disponibles.

## Evaluación de las respuestas del LLM

Mide qué tan bien responde el LLM con cada estrategia de chunking (las 10 consultas del experimento, modo híbrido,
top-5). Un segundo LLM, el juez, califica cada respuesta con `faithfulness`, `answer_relevancy` y `context_recall`
(las métricas de RAGAS) y `exactitud` frente a la respuesta esperada. Necesita `GROQ_API_KEY`.

```bash
docker compose run --rm jupyter python scripts/evaluar_llm.py
```

Genera con `GROQ_MODEL` y juzga con `GROQ_MODEL_EVAL` (por defecto `openai/gpt-oss-120b`, distinto del generador).
Guarda cada respuesta en `consultas` y sus puntajes en `evaluaciones`, y escribe `resultados/evaluacion_llm.md/.json`.
Son 40 llamadas a Groq; si se alcanza el límite del plan gratuito (429), el script espera y reintenta.
El notebook (sección 17) muestra la última corrida guardada.

## Pruebas

```bash
python -m pytest tests -q                                              # sin MongoDB
docker compose run --rm jupyter python scripts/verificar_validaciones.py   # contra MongoDB
```


## Dataset

El dataset se construye con `scripts/construir_dataset.py` a partir de un catálogo curado
(`src/turismorag/dataset/catalogo.py`): ~70 % de destinos de Colombia y ~30 % del mundo.
Los textos vienen de Wikipedia y Wikivoyage y las fotos de Wikimedia Commons (licencias CC;
la atribución queda en cada documento e imagen y en `data/README.md`).

```bash
# prueba rápida con pocas entradas
docker compose run --rm jupyter python scripts/construir_dataset.py --limite 3
# dataset completo (≥100 documentos y ≥50 imágenes)
docker compose run --rm jupyter python scripts/construir_dataset.py
```

Salida en `data/`: `ciudades.json`, `lugares.json`, `documentos.json`, `imagenes_meta.json` y
`README.md` (resumen, fuentes y títulos no encontrados). Las fotos se guardan en
`data/imagenes/` (ignorado por git). Los `_id` son estables, así que cargar dos veces no duplica.

### Embeddings de imágenes y carga a MongoDB

```bash
docker compose run --rm jupyter python scripts/embeber_imagenes.py   # CLIP (512) -> data/imagenes.json
docker compose run --rm jupyter python scripts/cargar_dataset.py     # ciudades, lugares, documentos, imagenes
docker compose run --rm jupyter python scripts/ingestar_chunks.py    # chunks con embeddings de texto
```

CLIP (`clip-ViT-B-32`, vía sentence-transformers) codifica fotos y textos en el mismo espacio,
lo que permite buscar imagen→imagen y texto→imagen con `idx_vector_imagenes`. Las cargas son
idempotentes (reemplazan por `_id`). La primera ejecución descarga el modelo (~600 MB).

### Búsqueda de imágenes y multimodal

| Endpoint | Qué hace |
|---|---|
| `POST /search/imagenes` | `{"consulta": "catedral de sal"}` (texto→imagen) o `{"imagen_id": "<ObjectId>"}` (imagen→imagen, sin devolver la propia foto) |
| `POST /search/imagenes/subir` | Sube un archivo y devuelve las fotos más parecidas (necesita `python-multipart`) |
| `POST /search/multimodal` | Una consulta de texto devuelve fragmentos de texto (MiniLM) y fotos (CLIP) |
| `GET /imagenes/<archivo>` | Descarga la foto (el campo `url` de cada resultado) |

Todas admiten filtrar por `id_ciudad`, que se aplica dentro del índice `idx_vector_imagenes`.
Después de actualizar `requirements.txt` hay que reconstruir la imagen: `docker compose build`.

### Usuarios, historial y analítica

| Endpoint | Qué hace |
|---|---|
| `POST /usuarios` | Crea un usuario `{nombre, email, rol}` y devuelve su `id` |
| `POST /search` y `POST /rag` con `id_usuario` | Además registran la consulta en `consultas` (historial completo, referenciado) y en `usuarios.consultas_recientes` (últimas 20, embebidas con `$push` + `$slice`) |
| `GET /usuarios/{id}/historial` | Las últimas consultas del usuario con una sola lectura |
| `GET /ciudades/{id}/resumen` | Ciudad con sus lugares por tipo, documentos por idioma y eventos (`$lookup` + `$group`) |
| `GET /analitica/precios?tipo=hotel` | Precio promedio, mínimo y máximo de hoteles y restaurantes por ciudad (`$group` + `$lookup`) |
| `GET /eventos?desde=2027-01-01&hasta=2027-03-31` | Eventos entre dos fechas con el nombre de su ciudad |

### Datos sintéticos (hoteles, restaurantes y eventos)

El dataset de Wikipedia no trae precios ni estrellas, así que `lugares` solo tenía atracciones y `eventos` estaba vacía.
Para ejercitar la colección polimórfica se generan registros sintéticos (nombres ficticios, `origen: "sintetico"`):

```bash
python scripts/construir_datos_sinteticos.py     # escribe data/lugares_sinteticos.json y data/eventos_sinteticos.json
docker compose run --rm jupyter python scripts/cargar_dataset.py
```

Son 12 hoteles, 10 restaurantes y 10 eventos (festivales reales con fechas aproximadas del próximo año).

## Verificar la API

Con la API levantada (`docker compose up -d api`):

```bash
docker compose run --rm jupyter python scripts/probar_api.py    # contra http://api:8000
python scripts/probar_api.py --api http://localhost:8000        # desde tu máquina
```

Comprueba `/health`, `/ready`, `/search` (estrategias, modos y filtros), `/rag`, las búsquedas de
imágenes (texto, imagen del dataset y subida), `/search/multimodal` y los errores esperados
(404, 413, 415, 422). `CORS_ORIGENES` (separados por coma) restringe los orígenes permitidos.
