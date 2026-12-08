"""Usuarios e historial de consultas.

Dos formas de guardar lo mismo, a propósito (decisión de la Entrega 1):
  - `consultas`: el historial COMPLETO, referenciado por `id_usuario` (crece sin límite).
  - `usuarios.consultas_recientes`: las últimas 20, EMBEBIDAS en el usuario, para
    mostrarlas con una sola lectura. `$push` con `$slice` mantiene el tope.
"""
from __future__ import annotations

from datetime import datetime, timezone

from bson import ObjectId
from pymongo.database import Database

from .schemas import MAX_CONSULTAS_RECIENTES


def crear_usuario(db: Database, nombre: str, email: str, rol: str = "turista") -> ObjectId:
    """Inserta un usuario. Lanza DuplicateKeyError si el email ya existe."""
    return db.usuarios.insert_one(
        {"nombre": nombre, "email": email, "rol": rol, "consultas_recientes": []}
    ).inserted_id


def existe_usuario(db: Database, id_usuario: str) -> bool:
    return db.usuarios.find_one({"_id": ObjectId(id_usuario)}, {"_id": 1}) is not None


def registrar_consulta(
    db: Database,
    *,
    id_usuario: str,
    texto: str,
    endpoint: str,
    estrategia: str | None,
    filtros: dict | None,
    chunk_ids: list[str],
    respuesta: str | None,
    latencia_ms: float,
    ahora: datetime | None = None,
) -> ObjectId:
    """Guarda la consulta completa y la agrega a las recientes del usuario."""
    ahora = ahora or datetime.now(timezone.utc)
    usuario = ObjectId(id_usuario)
    id_consulta = db.consultas.insert_one({
        "texto_pregunta": texto,
        "fecha": ahora,
        "id_usuario": usuario,
        "endpoint": endpoint,
        "filtros": filtros or {},
        "estrategia_chunking": estrategia,
        "chunks_recuperados": [ObjectId(c) for c in chunk_ids],
        "respuesta": respuesta,
        "latencia_ms": float(latencia_ms),
    }).inserted_id
    db.usuarios.update_one(
        {"_id": usuario},
        {"$push": {"consultas_recientes": {
            "$each": [{"id_consulta": id_consulta, "texto_pregunta": texto, "fecha": ahora}],
            "$slice": -MAX_CONSULTAS_RECIENTES,
        }}},
    )
    return id_consulta


def consultas_recientes(db: Database, id_usuario: str) -> list[dict] | None:
    """Las últimas consultas (más reciente primero), o None si el usuario no existe."""
    u = db.usuarios.find_one({"_id": ObjectId(id_usuario)}, {"consultas_recientes": 1})
    if u is None:
        return None
    return [
        {"id_consulta": str(c["id_consulta"]), "texto_pregunta": c["texto_pregunta"], "fecha": c["fecha"]}
        for c in reversed(u.get("consultas_recientes", []))
    ]
