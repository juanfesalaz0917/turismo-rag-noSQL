"""Ingesta: carga de datos desde JSON y generación de chunks con embeddings.

Flujo:
  1. `cargar_json` lee un archivo JSON (Extended JSON de MongoDB) y lo inserta
     en una colección; el validador de la colección rechaza lo que no cumpla.
  2. `ingestar` toma cada documento de `documentos`, lo divide con cada
     estrategia de chunking, calcula los embeddings y guarda un documento por
     chunk en `chunks`, con el campo `estrategia_chunking`.

Ambas son idempotentes: volver a ejecutarlas no duplica datos.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from bson import json_util
from pymongo import ReplaceOne
from pymongo.database import Database
from pymongo.errors import BulkWriteError

from .chunking import Tokenizador, chunkear
from .embeddings import Embebedor
from .schemas import ESTRATEGIAS_CHUNKING, SCHEMAS


# --- carga de datos -------------------------------------------------------
@dataclass
class ResultadoCarga:
    coleccion: str
    leidos: int = 0
    guardados: int = 0
    rechazados: list[str] = None  # un mensaje por documento rechazado

    def __post_init__(self):
        self.rechazados = self.rechazados or []


def cargar_json(db: Database, coleccion: str, ruta: str | Path) -> ResultadoCarga:
    """Inserta (o reemplaza por `_id`) los documentos de un archivo JSON."""
    if coleccion not in SCHEMAS:
        raise ValueError(f"Colección desconocida: {coleccion!r}. Opciones: {sorted(SCHEMAS)}")
    datos = json_util.loads(Path(ruta).read_text(encoding="utf-8"))
    if isinstance(datos, dict):
        datos = [datos]
    if not isinstance(datos, list):
        raise ValueError("El JSON debe ser un documento o una lista de documentos")

    res = ResultadoCarga(coleccion, leidos=len(datos))
    sin_id = [d for d in datos if "_id" not in d]
    if sin_id:
        raise ValueError(f"{len(sin_id)} documentos no tienen _id; cada uno debe traer el suyo")
    if not datos:
        return res

    operaciones = [ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in datos]
    try:
        r = db[coleccion].bulk_write(operaciones, ordered=False)
        res.guardados = r.upserted_count + r.matched_count
    except BulkWriteError as e:
        for fallo in e.details.get("writeErrors", []):
            doc = datos[fallo["index"]]
            etiqueta = doc.get("titulo") or doc.get("nombre") or str(doc["_id"])
            res.rechazados.append(f"{etiqueta}: {fallo.get('errmsg', 'rechazado')}")
        res.guardados = len(datos) - len(res.rechazados)
    return res


ARCHIVOS_DATASET = (
    ("ciudades", "ciudades.json"),
    ("lugares", "lugares.json"),
    ("documentos", "documentos.json"),
    ("imagenes", "imagenes.json"),
)
# Se cargan si existen (los genera scripts/construir_datos_sinteticos.py) y, si
# faltan, no se reportan como ausentes. Van después de `ciudades` y `lugares`.
ARCHIVOS_OPCIONALES = (
    ("lugares", "lugares_sinteticos.json"),
    ("eventos", "eventos_sinteticos.json"),
)


def cargar_dataset(db: Database, carpeta: str | Path) -> tuple[list[ResultadoCarga], list[str]]:
    """Carga los JSON del dataset en orden (ciudades primero, porque las demás
    colecciones las referencian). Los archivos que no existan se omiten y se
    devuelven en la segunda lista."""
    carpeta = Path(carpeta)
    resultados, ausentes = [], []
    for coleccion, nombre in (*ARCHIVOS_DATASET[:2], *ARCHIVOS_OPCIONALES, *ARCHIVOS_DATASET[2:]):
        if (coleccion, nombre) in ARCHIVOS_OPCIONALES:
            if (carpeta / nombre).is_file():
                resultados.append(cargar_json(db, coleccion, carpeta / nombre))
            continue
        ruta = carpeta / nombre
        if ruta.is_file():
            resultados.append(cargar_json(db, coleccion, ruta))
        else:
            ausentes.append(f"{nombre} no existe" + (
                " (genéralo con scripts/embeber_imagenes.py)" if coleccion == "imagenes" else ""))
    return resultados, ausentes


# --- chunks ---------------------------------------------------------------
def construir_chunks(
    doc: dict,
    estrategia: str,
    tok: Tokenizador,
    embebedor: Embebedor,
    ahora: datetime | None = None,
) -> list[dict]:
    """Chunks de un documento, listos para insertar en `chunks`.

    Cada chunk copia del documento padre los campos por los que se filtra en
    $vectorSearch (idioma, fecha, id_ciudad, tipo_documento).
    """
    texto = doc.get("contenido_texto") or ""
    trozos = chunkear(estrategia, texto, tok)
    if not trozos:
        return []
    vectores = embebedor.codificar([t.texto for t in trozos])
    ahora = ahora or datetime.now(timezone.utc)
    return [
        {
            "doc_id": doc["_id"],
            "chunk_index": t.indice,
            "estrategia_chunking": estrategia,
            "parametros": t.parametros,
            "chunk_texto": t.texto,
            "num_tokens": t.num_tokens,
            "embedding": [float(x) for x in v],
            "modelo": embebedor.nombre_corto,
            "idioma": doc["idioma"],
            "fecha": doc["fecha"],
            "id_ciudad": doc.get("id_ciudad"),
            "tipo_documento": doc["tipo"],
            "fecha_ingesta": ahora,
        }
        for t, v in zip(trozos, vectores)
    ]


@dataclass
class Estadisticas:
    estrategia: str
    documentos: int = 0
    chunks: int = 0
    tokens: int = 0
    caracteres: int = 0

    @property
    def tokens_promedio(self) -> float:
        return self.tokens / self.chunks if self.chunks else 0.0

    @property
    def caracteres_promedio(self) -> float:
        return self.caracteres / self.chunks if self.chunks else 0.0


def ingestar(
    db: Database,
    estrategias: list[str] | None = None,
    embebedor: Embebedor | None = None,
    tok: Tokenizador | None = None,
    filtro: dict | None = None,
    reemplazar: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Estadisticas]:
    """Genera y guarda los chunks de los documentos que cumplan `filtro`.

    Con `reemplazar=True` (por defecto) borra antes los chunks que ese documento
    ya tenía con esa estrategia, así que se puede repetir sin duplicar.
    """
    estrategias = estrategias or list(ESTRATEGIAS_CHUNKING)
    desconocidas = set(estrategias) - set(ESTRATEGIAS_CHUNKING)
    if desconocidas:
        raise ValueError(f"Estrategias desconocidas: {sorted(desconocidas)}")
    embebedor = embebedor or Embebedor()
    tok = tok or embebedor.tokenizador()

    stats = {e: Estadisticas(e) for e in estrategias}
    documentos = list(db.documentos.find(filtro or {}))
    log(f"Documentos a procesar: {len(documentos)} | estrategias: {', '.join(estrategias)}")

    for n, doc in enumerate(documentos, 1):
        for est in estrategias:
            chunks = construir_chunks(doc, est, tok, embebedor)
            if reemplazar:
                db.chunks.delete_many({"doc_id": doc["_id"], "estrategia_chunking": est})
            if chunks:
                db.chunks.insert_many(chunks)
            s = stats[est]
            s.documentos += 1
            s.chunks += len(chunks)
            s.tokens += sum(c["num_tokens"] for c in chunks)
            s.caracteres += sum(len(c["chunk_texto"]) for c in chunks)
        if n % 10 == 0 or n == len(documentos):
            log(f"  … {n}/{len(documentos)} documentos")
    return stats
