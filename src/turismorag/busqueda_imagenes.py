"""Búsqueda de imágenes por similitud con CLIP.

  - texto -> imagen: el texto se codifica con CLIP (mismo espacio que las fotos).
  - imagen -> imagen: la foto de consulta (archivo subido o una ya guardada).

Usa $vectorSearch sobre `imagenes.embedding` (índice idx_vector_imagenes) y
puede filtrar por ciudad. El puntaje es la similitud coseno normalizada de Atlas.
"""
from __future__ import annotations

import io
from pathlib import Path

from bson import ObjectId
from pymongo.database import Database
from pymongo.errors import OperationFailure

from .indexes import INDICES_VECTORIALES
from .retrieval import RecuperacionError

INDICE_IMAGENES = INDICES_VECTORIALES["imagenes"][0]


class ImagenNoEncontrada(LookupError):
    """El `_id` de la imagen de consulta no existe."""


class ImagenInvalida(ValueError):
    """El archivo subido no es una imagen que se pueda leer."""


class BuscadorImagenes:
    def __init__(self, db: Database, clip):
        self.db = db
        self.clip = clip

    def _vectorial(self, vector: list[float], k: int, id_ciudad: str | None) -> list[dict]:
        busqueda = {
            "index": INDICE_IMAGENES,
            "path": "embedding",
            "queryVector": vector,
            "numCandidates": min(max(100, k * 20), 10000),
            "limit": k,
        }
        if id_ciudad:
            busqueda["filter"] = {"id_ciudad": ObjectId(str(id_ciudad))}
        pipeline = [
            {"$vectorSearch": busqueda},
            {"$addFields": {"puntaje": {"$meta": "vectorSearchScore"}}},
            {"$project": {"embedding": 0}},
        ]
        try:
            return list(self.db.imagenes.aggregate(pipeline))
        except OperationFailure as e:
            raise RecuperacionError(
                f"Falló $vectorSearch de imágenes (¿existe el índice {INDICE_IMAGENES} y está "
                f"en READY? Ejecuta scripts/init_db.py): {e}"
            ) from e

    # --- API pública ------------------------------------------------------
    def por_texto(self, consulta: str, k: int = 5, id_ciudad: str | None = None) -> list[dict]:
        vector = [float(x) for x in self.clip.codificar_textos([consulta])[0]]
        return self._presentar(self._vectorial(vector, k, id_ciudad))

    def por_archivo(self, contenido: bytes, k: int = 5, id_ciudad: str | None = None) -> list[dict]:
        try:
            vector = self.clip.codificar_imagenes([io.BytesIO(contenido)])[0]
        except ImportError:
            raise
        except Exception as e:  # PIL no pudo abrirla
            raise ImagenInvalida(f"No se pudo leer la imagen: {e}") from e
        return self._presentar(self._vectorial([float(x) for x in vector], k, id_ciudad))

    def por_imagen_id(self, imagen_id: str, k: int = 5, id_ciudad: str | None = None) -> list[dict]:
        """Parecidas a una imagen ya guardada; la propia imagen no se devuelve."""
        doc = self.db.imagenes.find_one({"_id": ObjectId(str(imagen_id))}, {"embedding": 1})
        if not doc:
            raise ImagenNoEncontrada(f"No existe la imagen {imagen_id}")
        encontrados = self._vectorial([float(x) for x in doc["embedding"]], k + 1, id_ciudad)
        propios = str(doc["_id"])
        return self._presentar([d for d in encontrados if str(d["_id"]) != propios][:k])

    def _presentar(self, docs: list[dict]) -> list[dict]:
        ids = list({d["id_ciudad"] for d in docs if d.get("id_ciudad")})
        ciudades = {
            c["_id"]: c.get("nombre")
            for c in self.db.ciudades.find({"_id": {"$in": ids}}, {"nombre": 1})
        } if ids else {}
        return [
            {
                "imagen_id": str(d["_id"]),
                "ruta_archivo": d["ruta_archivo"],
                "url": f"/imagenes/{Path(d['ruta_archivo']).name}",
                "descripcion": d["descripcion"],
                "licencia": d["licencia"],
                "autor": d.get("autor"),
                "etiquetas": d.get("etiquetas", []),
                "id_ciudad": str(d["id_ciudad"]),
                "ciudad": ciudades.get(d.get("id_ciudad")),
                "puntaje": float(d["puntaje"]),
            }
            for d in docs
        ]
