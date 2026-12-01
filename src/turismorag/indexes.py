"""Definición de TODOS los índices del proyecto.

El script de inicialización aplica esta lista tal cual y elimina los índices
que sobren, de modo que la base de datos siempre coincide con esta definición.

Dos tipos de índice:
  - INDICES: índices normales de MongoDB (compuestos, texto, 2dsphere...).
  - INDICES_VECTORIALES: índices de Atlas Vector Search ($vectorSearch).
    En Atlas M0 solo se permiten 3 índices de búsqueda en total; aquí se
    usan 2 y queda 1 libre.
"""
from __future__ import annotations

from .schemas import DIM_IMAGEN, DIM_TEXTO

ASC, DESC = 1, -1

# coleccion -> lista de (claves, opciones). Toda opción lleva "name".
INDICES: dict[str, list[tuple[list[tuple[str, object]], dict]]] = {
    "ciudades": [
        ([("pais", ASC), ("nombre", ASC)], {"name": "idx_pais_nombre", "unique": True}),
        ([("indicadores.tipo", ASC), ("indicadores.anio", DESC)], {"name": "idx_indicadores"}),
        ([("ubicacion", "2dsphere")], {"name": "idx_ubicacion"}),
    ],
    "lugares": [
        # Sirve a hoteles y restaurantes por ciudad y precio, y a atracciones
        # por ciudad y tipo (prefijo id_ciudad + tipo).
        ([("id_ciudad", ASC), ("tipo", ASC), ("precio_promedio", ASC)],
         {"name": "idx_ciudad_tipo_precio"}),
        # Índice PARCIAL: solo existe para los documentos con tipo "hotel".
        ([("id_ciudad", ASC), ("estrellas", DESC)],
         {"name": "idx_hoteles_estrellas", "partialFilterExpression": {"tipo": "hotel"}}),
        ([("ubicacion", "2dsphere")], {"name": "idx_ubicacion"}),
    ],
    "eventos": [
        ([("id_ciudad", ASC), ("fecha_inicio", ASC)], {"name": "idx_ciudad_fecha"}),
        ([("tipo_evento", ASC), ("fecha_inicio", ASC)], {"name": "idx_tipo_fecha"}),
    ],
    "documentos": [
        # Obligatorio por el enunciado.
        ([("fecha", ASC), ("idioma", ASC)], {"name": "idx_fecha_idioma"}),
        # Obligatorio por el enunciado. `language_override` usa el campo
        # `idioma` ("es"/"en") para aplicar el stemming correcto a cada texto.
        ([("titulo", "text"), ("contenido_texto", "text")],
         {"name": "idx_texto", "default_language": "spanish",
          "language_override": "idioma", "weights": {"titulo": 3, "contenido_texto": 1}}),
        ([("id_ciudad", ASC), ("tipo", ASC), ("fecha", DESC)], {"name": "idx_ciudad_tipo_fecha"}),
    ],
    "imagenes": [
        ([("id_lugar", ASC)], {"name": "idx_lugar"}),
        ([("id_evento", ASC)], {"name": "idx_evento"}),
        ([("etiquetas", ASC)], {"name": "idx_etiquetas"}),
    ],
    "chunks": [
        # Evita chunks duplicados y permite listar/comparar estrategias.
        ([("doc_id", ASC), ("estrategia_chunking", ASC), ("chunk_index", ASC)],
         {"name": "idx_doc_estrategia_indice", "unique": True}),
        # Parte léxica de la búsqueda híbrida (se fusiona con $vectorSearch).
        ([("chunk_texto", "text")],
         {"name": "idx_texto_chunk", "default_language": "spanish", "language_override": "idioma"}),
    ],
    "usuarios": [
        ([("email", ASC)], {"name": "idx_email", "unique": True}),
    ],
    "consultas": [
        ([("id_usuario", ASC), ("fecha", DESC)], {"name": "idx_usuario_fecha"}),
    ],
    "evaluaciones": [
        ([("id_consulta", ASC)], {"name": "idx_consulta"}),
        ([("estrategia_chunking", ASC), ("fecha", DESC)], {"name": "idx_estrategia_fecha"}),
    ],
}

# coleccion -> (nombre, definición). Todos los campos "filter" existen en
# cada documento de la colección (el validador de chunks los exige).
INDICES_VECTORIALES: dict[str, tuple[str, dict]] = {
    "chunks": (
        "idx_vector_chunks",
        {
            "fields": [
                {"type": "vector", "path": "embedding",
                 "numDimensions": DIM_TEXTO, "similarity": "cosine"},
                {"type": "filter", "path": "estrategia_chunking"},
                {"type": "filter", "path": "idioma"},
                {"type": "filter", "path": "fecha"},
                {"type": "filter", "path": "id_ciudad"},
                {"type": "filter", "path": "tipo_documento"},
            ]
        },
    ),
    "imagenes": (
        "idx_vector_imagenes",
        {
            "fields": [
                {"type": "vector", "path": "embedding",
                 "numDimensions": DIM_IMAGEN, "similarity": "cosine"},
                {"type": "filter", "path": "id_ciudad"},
                {"type": "filter", "path": "etiquetas"},
            ]
        },
    ),
}
