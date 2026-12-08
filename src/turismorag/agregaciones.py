"""Consultas analíticas con el Aggregation Framework.

Usan `$match`, `$group`, `$lookup`, `$project`, `$unwind` y `$sort`. Cada función
arma el pipeline en una función `pipeline_*` (se prueba sin MongoDB) y la ejecuta.

Cuándo SÍ se usa `$lookup` en este proyecto: en las consultas analíticas sobre las
colecciones referenciadas (ciudades <- lugares / eventos / documentos). En la
búsqueda vectorial NO: ahí los chunks copian los campos de filtro para no unir
colecciones en cada petición (ver schemas.py).
"""
from __future__ import annotations

from datetime import datetime

from bson import ObjectId
from pymongo.database import Database

TIPOS_CON_PRECIO = ["hotel", "restaurante"]


def _igual_a_ciudad(campo: str = "id_ciudad") -> dict:
    return {"$match": {"$expr": {"$eq": [f"${campo}", "$$ciudad"]}}}


def pipeline_resumen_ciudad(id_ciudad: ObjectId) -> list[dict]:
    """Una ciudad con sus lugares por tipo, documentos por idioma y eventos."""
    return [
        {"$match": {"_id": id_ciudad}},
        {"$lookup": {
            "from": "lugares", "let": {"ciudad": "$_id"}, "as": "lugares_por_tipo",
            "pipeline": [
                _igual_a_ciudad(),
                {"$group": {"_id": "$tipo", "total": {"$sum": 1},
                            "precio_promedio": {"$avg": "$precio_promedio"}}},
                {"$sort": {"_id": 1}},
            ],
        }},
        {"$lookup": {
            "from": "documentos", "let": {"ciudad": "$_id"}, "as": "documentos_por_idioma",
            "pipeline": [
                _igual_a_ciudad(),
                {"$group": {"_id": "$idioma", "total": {"$sum": 1}}},
                {"$sort": {"_id": 1}},
            ],
        }},
        {"$lookup": {"from": "eventos", "localField": "_id", "foreignField": "id_ciudad", "as": "eventos"}},
        {"$project": {
            "_id": 0,
            "id": {"$toString": "$_id"},
            "nombre": 1, "departamento": 1, "pais": 1, "poblacion": 1,
            "lugares_por_tipo": {"$map": {"input": "$lugares_por_tipo", "as": "g", "in": {
                "tipo": "$$g._id", "total": "$$g.total",
                "precio_promedio": {"$round": ["$$g.precio_promedio", 0]}}}},
            "documentos_por_idioma": {"$map": {"input": "$documentos_por_idioma", "as": "g", "in": {
                "idioma": "$$g._id", "total": "$$g.total"}}},
            "eventos": {"$map": {"input": "$eventos", "as": "e", "in": {
                "nombre": "$$e.nombre", "fecha_inicio": "$$e.fecha_inicio"}}},
        }},
    ]


def pipeline_precios(tipo: str | None = None, id_ciudad: ObjectId | None = None) -> list[dict]:
    """Precio promedio, mínimo y máximo de hoteles y restaurantes por ciudad."""
    filtro: dict = {"tipo": tipo if tipo else {"$in": TIPOS_CON_PRECIO},
                    "precio_promedio": {"$exists": True}}
    if id_ciudad:
        filtro["id_ciudad"] = id_ciudad
    return [
        {"$match": filtro},
        {"$group": {"_id": {"id_ciudad": "$id_ciudad", "tipo": "$tipo"}, "total": {"$sum": 1},
                    "promedio": {"$avg": "$precio_promedio"},
                    "minimo": {"$min": "$precio_promedio"}, "maximo": {"$max": "$precio_promedio"}}},
        {"$lookup": {"from": "ciudades", "localField": "_id.id_ciudad", "foreignField": "_id", "as": "ciudad"}},
        {"$unwind": "$ciudad"},
        {"$project": {"_id": 0, "ciudad": "$ciudad.nombre", "tipo": "$_id.tipo", "total": 1,
                      "precio_promedio": {"$round": ["$promedio", 0]}, "minimo": 1, "maximo": 1}},
        {"$sort": {"ciudad": 1, "tipo": 1}},
    ]


def pipeline_eventos(desde: datetime, hasta: datetime | None = None, limite: int = 20) -> list[dict]:
    """Eventos que empiezan en [desde, hasta], con el nombre de su ciudad."""
    fecha: dict = {"$gte": desde}
    if hasta:
        fecha["$lte"] = hasta
    return [
        {"$match": {"fecha_inicio": fecha}},
        {"$sort": {"fecha_inicio": 1}},
        {"$limit": limite},
        {"$lookup": {"from": "ciudades", "localField": "id_ciudad", "foreignField": "_id", "as": "ciudad"}},
        {"$unwind": "$ciudad"},
        {"$project": {"_id": 0, "nombre": 1, "tipo_evento": 1, "fecha_inicio": 1, "fecha_fin": 1,
                      "precio_entrada": 1, "ciudad": "$ciudad.nombre"}},
    ]


def resumen_ciudad(db: Database, id_ciudad: ObjectId) -> dict | None:
    return next(iter(db.ciudades.aggregate(pipeline_resumen_ciudad(id_ciudad))), None)


def precios(db: Database, tipo: str | None = None, id_ciudad: ObjectId | None = None) -> list[dict]:
    return list(db.lugares.aggregate(pipeline_precios(tipo, id_ciudad)))


def eventos(db: Database, desde: datetime, hasta: datetime | None = None, limite: int = 20) -> list[dict]:
    return list(db.eventos.aggregate(pipeline_eventos(desde, hasta, limite)))
