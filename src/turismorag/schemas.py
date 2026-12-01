"""Reglas de validación ($jsonSchema) de todas las colecciones.

Este archivo es la ÚNICA fuente de los esquemas: lo usan el script
`scripts/init_db.py`, el notebook y las pruebas. Así el documento, el
notebook y el script no pueden volver a quedar desalineados.

Colecciones (9):
    ciudades, lugares, eventos, documentos, imagenes,
    chunks, usuarios, consultas, evaluaciones

Cambios frente a la Entrega 1:
  - `Noticias` desaparece: las noticias son documentos con tipo "noticia".
  - `Hoteles`, `Restaurantes` y `Lugares` se unen en `lugares` (polimórfica).
  - `Etiquetas` desaparece: las etiquetas viven en `imagenes.etiquetas`.
  - Una sola colección de fragmentos: `chunks`.
  - Nombres en minúscula, como en el enunciado.
"""
from __future__ import annotations

DIM_TEXTO = 384    # all-MiniLM-L6-v2
DIM_IMAGEN = 512   # clip-vit-base-patch32

IDIOMAS = ["es", "en"]
ESTRATEGIAS_CHUNKING = ["fixed-size", "sentence-aware", "semantic"]
TIPOS_DOCUMENTO = ["noticia", "guia", "articulo", "reporte"]
TIPOS_LUGAR_ATRACCION = [
    "museo", "parque", "mirador", "iglesia", "plaza", "reserva_natural", "otro",
]
TIPOS_LUGAR = ["hotel", "restaurante", *TIPOS_LUGAR_ATRACCION]
MAX_CONSULTAS_RECIENTES = 20
MAX_INDICADORES = 30  # hasta 6 tipos de indicador x 5 años

# --- piezas reutilizables -------------------------------------------------
# "number" acepta int, long, double y decimal. Se usa en precios y valores
# porque desde Python 350000 se guarda como int y 350000.0 como double:
# con bsonType "double" el primero era rechazado (error de la Entrega 1).
NUMERO = {"bsonType": "number"}
NUMERO_NO_NEGATIVO = {"bsonType": "number", "minimum": 0}
TEXTO = {"bsonType": "string", "minLength": 1}
FECHA = {"bsonType": "date"}
OID = {"bsonType": "objectId"}
OID_O_NULO = {"bsonType": ["objectId", "null"]}
LISTA_OID = {"bsonType": "array", "items": {"bsonType": "objectId"}}
LISTA_TEXTO = {"bsonType": "array", "items": {"bsonType": "string"}}
PUNTO_GEOJSON = {
    "bsonType": "object",
    "required": ["type", "coordinates"],
    "properties": {
        "type": {"enum": ["Point"]},
        "coordinates": {
            "bsonType": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {"bsonType": "double"},
        },
    },
}


def vector(dimensiones: int) -> dict:
    """Arreglo de exactamente `dimensiones` números de tipo double."""
    return {
        "bsonType": "array",
        "minItems": dimensiones,
        "maxItems": dimensiones,
        "items": {"bsonType": "double"},
    }


# --- esquemas -------------------------------------------------------------
SCHEMAS: dict[str, dict] = {
    # Ciudad con indicadores EMBEBIDOS y ACOTADOS (últimos 5 años por tipo).
    "ciudades": {
        "bsonType": "object",
        "required": ["nombre", "departamento", "pais", "descripcion"],
        "properties": {
            "nombre": TEXTO,
            "departamento": TEXTO,
            "pais": TEXTO,
            "descripcion": TEXTO,
            "poblacion": {"bsonType": ["int", "long"], "minimum": 0},
            "ubicacion": PUNTO_GEOJSON,
            "indicadores": {
                "bsonType": "array",
                "maxItems": MAX_INDICADORES,
                "items": {
                    "bsonType": "object",
                    "required": ["tipo", "valor", "anio"],
                    "properties": {
                        "tipo": TEXTO,
                        "valor": NUMERO,
                        "anio": {"bsonType": "int", "minimum": 2000, "maximum": 2100},
                        "fuente": {"bsonType": "string"},
                    },
                },
            },
            "fecha_actualizacion": FECHA,
        },
    },
    # Colección POLIMÓRFICA: hoteles, restaurantes y atracciones comparten
    # colección. Los campos comunes son obligatorios para todos y cada tipo
    # exige sus propios campos (oneOf con `tipo` como discriminador).
    "lugares": {
        "bsonType": "object",
        "required": ["nombre", "tipo", "descripcion", "id_ciudad"],
        "properties": {
            "nombre": TEXTO,
            "tipo": {"enum": TIPOS_LUGAR},
            "descripcion": TEXTO,
            "id_ciudad": OID,
            "direccion": {"bsonType": "string"},
            "ubicacion": PUNTO_GEOJSON,
            "precio_promedio": NUMERO_NO_NEGATIVO,
            "imagenes": LISTA_OID,
        },
        "oneOf": [
            {   # hotel: estrellas y precio por noche obligatorios
                "properties": {
                    "tipo": {"enum": ["hotel"]},
                    "estrellas": {"bsonType": "int", "minimum": 1, "maximum": 5},
                    "servicios": LISTA_TEXTO,
                },
                "required": ["estrellas", "precio_promedio"],
            },
            {   # restaurante: tipo de comida y precio promedio obligatorios
                "properties": {
                    "tipo": {"enum": ["restaurante"]},
                    "tipo_comida": TEXTO,
                    "platos_tipicos": LISTA_TEXTO,
                },
                "required": ["tipo_comida", "precio_promedio"],
            },
            {   # atracciones: campos opcionales propios
                "properties": {
                    "tipo": {"enum": TIPOS_LUGAR_ATRACCION},
                    "horario": {"bsonType": "string"},
                    "precio_entrada": NUMERO_NO_NEGATIVO,
                    "tematica": {"bsonType": "string"},
                },
            },
        ],
    },
    "eventos": {
        "bsonType": "object",
        "required": ["nombre", "tipo_evento", "fecha_inicio", "descripcion", "id_ciudad"],
        "properties": {
            "nombre": TEXTO,
            "tipo_evento": TEXTO,
            "fecha_inicio": FECHA,
            "fecha_fin": FECHA,
            "descripcion": TEXTO,
            "id_ciudad": OID,
            "id_lugar": OID_O_NULO,
            "precio_entrada": NUMERO_NO_NEGATIVO,
            "imagenes": LISTA_OID,
        },
    },
    # Corpus del RAG. Las noticias viven aquí (tipo = "noticia").
    # `metadatos` cambia según el tipo de documento: esa es la variabilidad
    # dentro de una misma colección que justifica el modelo documental.
    "documentos": {
        "bsonType": "object",
        "required": [
            "titulo", "tipo", "idioma", "fecha", "fuente",
            "contenido_texto", "id_ciudad",
        ],
        "properties": {
            "titulo": TEXTO,
            "tipo": {"enum": TIPOS_DOCUMENTO},
            "idioma": {"enum": IDIOMAS},
            "fecha": FECHA,
            "fuente": {
                "bsonType": "object",
                "required": ["nombre"],
                "properties": {
                    "nombre": TEXTO,
                    "url": {"bsonType": "string"},
                    "licencia": {"bsonType": "string"},
                },
            },
            "contenido_texto": {"bsonType": "string", "minLength": 50},
            "id_ciudad": OID_O_NULO,  # null en documentos regionales
            "region": {"bsonType": "string"},
            "metadatos": {"bsonType": "object"},
            "imagenes": LISTA_OID,
        },
    },
    "imagenes": {
        "bsonType": "object",
        "required": [
            "ruta_archivo", "descripcion", "licencia", "id_ciudad",
            "embedding", "modelo",
        ],
        "properties": {
            "ruta_archivo": TEXTO,
            "url_origen": {"bsonType": "string"},
            "licencia": TEXTO,
            "descripcion": TEXTO,
            "etiquetas": LISTA_TEXTO,
            "id_ciudad": OID,
            "id_lugar": OID_O_NULO,
            "id_evento": OID_O_NULO,
            "embedding": vector(DIM_IMAGEN),
            "modelo": TEXTO,
        },
    },
    # Cada chunk copia del documento padre los campos por los que se filtra
    # en $vectorSearch (idioma, fecha, id_ciudad, tipo_documento): así el
    # filtro se aplica dentro del índice vectorial, sin $lookup.
    "chunks": {
        "bsonType": "object",
        "required": [
            "doc_id", "chunk_index", "estrategia_chunking", "chunk_texto",
            "num_tokens", "embedding", "modelo", "idioma", "fecha",
            "id_ciudad", "tipo_documento", "fecha_ingesta",
        ],
        "properties": {
            "doc_id": OID,
            "chunk_index": {"bsonType": "int", "minimum": 0},
            "estrategia_chunking": {"enum": ESTRATEGIAS_CHUNKING},
            "parametros": {"bsonType": "object"},
            "chunk_texto": TEXTO,
            "num_tokens": {"bsonType": "int", "minimum": 1, "maximum": 256},
            "embedding": vector(DIM_TEXTO),
            "modelo": TEXTO,
            "idioma": {"enum": IDIOMAS},
            "fecha": FECHA,
            "id_ciudad": OID_O_NULO,
            "tipo_documento": {"enum": TIPOS_DOCUMENTO},
            "fecha_ingesta": FECHA,
        },
    },
    # Historial reciente EMBEBIDO y ACOTADO a 20 consultas.
    "usuarios": {
        "bsonType": "object",
        "required": ["nombre", "email", "rol"],
        "properties": {
            "nombre": TEXTO,
            "email": {"bsonType": "string", "pattern": "^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$"},
            "rol": {"enum": ["turista", "analista", "administrador"]},
            "consultas_recientes": {
                "bsonType": "array",
                "maxItems": MAX_CONSULTAS_RECIENTES,
                "items": {
                    "bsonType": "object",
                    "required": ["id_consulta", "texto_pregunta", "fecha"],
                    "properties": {
                        "id_consulta": OID,
                        "texto_pregunta": TEXTO,
                        "fecha": FECHA,
                    },
                },
            },
        },
    },
    "consultas": {
        "bsonType": "object",
        "required": ["texto_pregunta", "fecha", "id_usuario", "endpoint"],
        "properties": {
            "texto_pregunta": TEXTO,
            "fecha": FECHA,
            "id_usuario": OID,
            "endpoint": {"enum": ["/search", "/rag"]},
            "filtros": {"bsonType": "object"},
            "estrategia_chunking": {"enum": [*ESTRATEGIAS_CHUNKING, None]},
            "chunks_recuperados": LISTA_OID,
            "respuesta": {"bsonType": ["string", "null"]},
            "latencia_ms": NUMERO_NO_NEGATIVO,
        },
    },
    "evaluaciones": {
        "bsonType": "object",
        "required": [
            "id_consulta", "faithfulness", "answer_relevancy",
            "context_recall", "modelo_eval", "fecha",
        ],
        "properties": {
            "id_consulta": OID,
            "estrategia_chunking": {"enum": ESTRATEGIAS_CHUNKING},
            "faithfulness": {"bsonType": "number", "minimum": 0, "maximum": 1},
            "answer_relevancy": {"bsonType": "number", "minimum": 0, "maximum": 1},
            "context_recall": {"bsonType": "number", "minimum": 0, "maximum": 1},
            "modelo_eval": TEXTO,
            "fecha": FECHA,
        },
    },
}

# Todas las colecciones rechazan (no solo advierten) los documentos inválidos.
VALIDATION_LEVEL = "strict"
VALIDATION_ACTION = "error"

COLECCIONES = list(SCHEMAS)

# Colecciones de la Entrega 1 (nombres antiguos). Atlas distingue mayúsculas,
# así que no chocan con las nuevas, pero se pueden borrar con
# `scripts/init_db.py --limpiar-antiguas`.
COLECCIONES_ANTIGUAS = [
    "Chunks_Embeddings", "Ciudades", "Consultas", "Etiquetas", "Evaluaciones",
    "Eventos", "Hoteles", "Imagenes", "Lugares", "Noticias", "Restaurantes", "Usuarios",
]
