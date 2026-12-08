"""Recuperación de chunks: búsqueda vectorial e híbrida.

  - vectorial: $vectorSearch sobre `chunks.embedding` (índice idx_vector_chunks).
    Los filtros por metadatos se aplican DENTRO del índice vectorial.
  - hibrida: la búsqueda vectorial más una búsqueda léxica con $text (índice
    idx_texto_chunk), fusionadas con Reciprocal Rank Fusion (RRF). Une lo
    semántico (sinónimos, paráfrasis) con lo exacto (nombres propios, cifras).

Siempre se busca dentro de UNA estrategia de chunking, para poder compararlas.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from bson import ObjectId
from pymongo.database import Database
from pymongo.errors import OperationFailure

from .indexes import INDICES_VECTORIALES

INDICE_VECTORIAL = INDICES_VECTORIALES["chunks"][0]
CONSTANTE_RRF = 60  # valor estándar del método RRF
IDIOMA_TEXTO = {"es": "spanish", "en": "english"}


class RecuperacionError(RuntimeError):
    """Falla de la base de datos al recuperar (índice ausente o sin listo, etc.)."""


def _inicio_del_dia(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def condiciones(estrategia: str, filtros: dict | None = None) -> list[dict]:
    """Condiciones MQL para $and. Todos los campos están declarados como
    `filter` en el índice vectorial."""
    f = filtros or {}
    c: list[dict] = [{"estrategia_chunking": estrategia}]
    if f.get("idioma"):
        c.append({"idioma": f["idioma"]})
    if f.get("tipo_documento"):
        c.append({"tipo_documento": f["tipo_documento"]})
    if f.get("id_ciudad"):
        c.append({"id_ciudad": ObjectId(str(f["id_ciudad"]))})
    if f.get("fecha_desde"):
        c.append({"fecha": {"$gte": _inicio_del_dia(f["fecha_desde"])}})
    if f.get("fecha_hasta"):  # inclusive: hasta el inicio del día siguiente
        c.append({"fecha": {"$lt": _inicio_del_dia(f["fecha_hasta"]) + timedelta(days=1)}})
    return c


def fusion_rrf(listas: list[list[dict]], k: int, constante: int = CONSTANTE_RRF) -> list[dict]:
    """Reciprocal Rank Fusion: cada chunk suma 1/(constante + posición) por cada
    lista donde aparece. Premia a los que salen bien ubicados en varias listas.
    El `puntaje` resultante NO es comparable con una similitud coseno."""
    acumulado: dict[Any, dict] = {}
    for lista in listas:
        for posicion, chunk in enumerate(lista, start=1):
            e = acumulado.setdefault(chunk["_id"], {"chunk": chunk, "puntaje": 0.0})
            e["puntaje"] += 1.0 / (constante + posicion)
    ordenados = sorted(acumulado.values(), key=lambda e: e["puntaje"], reverse=True)[:k]
    return [{**e["chunk"], "puntaje": e["puntaje"]} for e in ordenados]


class Recuperador:
    def __init__(self, db: Database, embebedor):
        self.db = db
        self.embebedor = embebedor

    # --- consultas a MongoDB ---------------------------------------------
    def _vectorial(self, vector: list[float], cond: list[dict], limite: int) -> list[dict]:
        pipeline = [
            {
                "$vectorSearch": {
                    "index": INDICE_VECTORIAL,
                    "path": "embedding",
                    "queryVector": vector,
                    "numCandidates": min(max(100, limite * 20), 10000),
                    "limit": limite,
                    "filter": {"$and": cond},
                }
            },
            {"$addFields": {"puntaje": {"$meta": "vectorSearchScore"}}},
            {"$project": {"embedding": 0}},
        ]
        try:
            return list(self.db.chunks.aggregate(pipeline))
        except OperationFailure as e:
            raise RecuperacionError(
                f"Falló $vectorSearch (¿existe el índice {INDICE_VECTORIAL} y está en READY? "
                f"Ejecuta scripts/init_db.py): {e}"
            ) from e

    def _texto(self, consulta: str, cond: list[dict], filtros: dict | None, limite: int) -> list[dict]:
        busqueda: dict[str, Any] = {"$search": consulta}
        idioma = IDIOMA_TEXTO.get((filtros or {}).get("idioma", ""))
        if idioma:
            busqueda["$language"] = idioma
        pipeline = [
            {"$match": {"$and": [{"$text": busqueda}, *cond]}},
            {"$addFields": {"puntaje": {"$meta": "textScore"}}},
            {"$sort": {"puntaje": -1}},
            {"$limit": limite},
            {"$project": {"embedding": 0}},
        ]
        try:
            return list(self.db.chunks.aggregate(pipeline))
        except OperationFailure as e:
            raise RecuperacionError(f"Falló la búsqueda de texto ($text): {e}") from e

    # --- API pública ------------------------------------------------------
    def buscar(
        self,
        consulta: str,
        modo: str = "hibrida",
        estrategia: str = "sentence-aware",
        k: int = 5,
        filtros: dict | None = None,
    ) -> list[dict]:
        """Devuelve hasta `k` chunks (sin el embedding), con el título del documento."""
        if modo not in ("vectorial", "hibrida"):
            raise ValueError(f"Modo desconocido: {modo!r}")
        cond = condiciones(estrategia, filtros)
        vector = [float(x) for x in self.embebedor.codificar([consulta])[0]]
        if modo == "vectorial":
            encontrados = self._vectorial(vector, cond, k)
        else:
            candidatos = max(k * 3, 15)
            encontrados = fusion_rrf(
                [
                    self._vectorial(vector, cond, candidatos),
                    self._texto(consulta, cond, filtros, candidatos),
                ],
                k,
            )
        return self._presentar(encontrados)

    def _presentar(self, chunks: list[dict]) -> list[dict]:
        ids = list({c["doc_id"] for c in chunks})
        titulos = {
            d["_id"]: d.get("titulo")
            for d in self.db.documentos.find({"_id": {"$in": ids}}, {"titulo": 1})
        } if ids else {}
        salida = []
        for c in chunks:
            fecha = c.get("fecha")
            salida.append(
                {
                    "chunk_id": str(c["_id"]),
                    "doc_id": str(c["doc_id"]),
                    "titulo": titulos.get(c["doc_id"]),
                    "chunk_texto": c["chunk_texto"],
                    "puntaje": float(c["puntaje"]),
                    "estrategia_chunking": c["estrategia_chunking"],
                    "idioma": c.get("idioma"),
                    "fecha": fecha.date() if isinstance(fecha, datetime) else fecha,
                }
            )
        return salida
