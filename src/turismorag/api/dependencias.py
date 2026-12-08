"""Servicios compartidos de la API (conexión a MongoDB, modelo y LLM).

Se crean la primera vez que se necesitan y se reutilizan. En las pruebas se
reemplazan con `app.dependency_overrides[obtener_servicios]`.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from fastapi import HTTPException, status
from pymongo import MongoClient

from .. import config
from ..busqueda_imagenes import BuscadorImagenes
from ..embeddings import embebedor_global
from ..imagenes import clip_global
from ..llm import ClienteGroq
from ..rag import GeneradorTexto
from ..retrieval import Recuperador


@dataclass
class Servicios:
    recuperador: Recuperador
    llm: GeneradorTexto
    imagenes: BuscadorImagenes | None = None


@lru_cache(maxsize=1)
def _crear_servicios() -> Servicios:
    cliente = MongoClient(config.uri_mongo(), serverSelectionTimeoutMS=5000)
    db = cliente[config.nombre_bd()]
    return Servicios(Recuperador(db, embebedor_global()), ClienteGroq(), BuscadorImagenes(db, clip_global()))


def obtener_servicios() -> Servicios:
    try:
        return _crear_servicios()
    except RuntimeError as e:  # configuración incompleta (p. ej. modo atlas sin credenciales)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
