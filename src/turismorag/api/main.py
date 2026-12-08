"""Aplicación FastAPI de TurismoRAG.

Ejecutar en local:
    uvicorn turismorag.api.main:app --reload --port 8000
Documentación interactiva: http://localhost:8000/docs
"""
from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pymongo.errors import PyMongoError

from .. import __version__
from ..busqueda_imagenes import ImagenInvalida, ImagenNoEncontrada
from ..llm import LLMError, LLMNoConfigurado
from ..rag import responder
from ..retrieval import RecuperacionError
from .dependencias import Servicios, obtener_servicios
from .modelos import (
    PATRON_OBJECT_ID,
    ChunkResultado,
    HealthResponse,
    ImagenResultado,
    MultimodalRequest,
    MultimodalResponse,
    RagRequest,
    RagResponse,
    SearchImagenesRequest,
    SearchImagenesResponse,
    SearchRequest,
    SearchResponse,
)

DESCRIPCION = (
    "Sistema RAG sobre información turística de Colombia con MongoDB: "
    "búsqueda vectorial e híbrida, y respuestas generadas por un LLM con el "
    "contexto recuperado."
)

app = FastAPI(title="TurismoRAG API", version=__version__, description=DESCRIPCION)

# CORS: por defecto abierto (desarrollo); en producción fija CORS_ORIGENES="https://a.com,https://b.com".
_origenes = [o.strip() for o in os.environ.get("CORS_ORIGENES", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origenes, allow_methods=["*"], allow_headers=["*"])

MAX_BYTES_IMAGEN = 5 * 1024 * 1024
TIPOS_IMAGEN = {"image/jpeg", "image/png", "image/webp"}

# Las fotos del dataset se sirven en /imagenes/<archivo> (si la carpeta existe).
DIR_IMAGENES = Path(__file__).resolve().parents[3] / "data" / "imagenes"
if DIR_IMAGENES.is_dir():
    app.mount("/imagenes", StaticFiles(directory=DIR_IMAGENES), name="imagenes")


def _recuperar(servicios: Servicios, consulta, modo, estrategia, k, filtros) -> list[ChunkResultado]:
    """Busca en MongoDB y traduce los errores de infraestructura a HTTP 503."""
    try:
        encontrados = servicios.recuperador.buscar(
            consulta,
            modo=modo,
            estrategia=estrategia,
            k=k,
            filtros=filtros.model_dump(exclude_none=True) if filtros else None,
        )
    except RecuperacionError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
    except PyMongoError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"MongoDB no responde: {e}") from e
    return [ChunkResultado(**r) for r in encontrados]


@app.get("/health", response_model=HealthResponse, tags=["sistema"])
def health() -> HealthResponse:
    """Comprueba que la API está arriba."""
    return HealthResponse(estado="ok", version=__version__)


@app.get("/ready", tags=["sistema"], summary="Comprueba que MongoDB responde")
def ready(servicios: Servicios = Depends(obtener_servicios)) -> dict:
    """Readiness: hace ping a MongoDB y cuenta los chunks (503 si no responde)."""
    try:
        servicios.recuperador.db.command("ping")
        chunks = servicios.recuperador.db.chunks.estimated_document_count()
    except PyMongoError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"MongoDB no responde: {e}") from e
    return {"estado": "ok", "chunks": chunks, "imagenes_configuradas": servicios.imagenes is not None}


@app.post(
    "/search",
    response_model=SearchResponse,
    tags=["recuperación"],
    summary="Búsqueda vectorial o híbrida de chunks",
)
def search(peticion: SearchRequest, servicios: Servicios = Depends(obtener_servicios)) -> SearchResponse:
    """Devuelve los k chunks más cercanos a la consulta, con filtros por metadatos."""
    t0 = time.perf_counter()
    resultados = _recuperar(
        servicios, peticion.consulta, peticion.modo, peticion.estrategia_chunking,
        peticion.k, peticion.filtros,
    )
    return SearchResponse(
        consulta=peticion.consulta,
        modo=peticion.modo,
        estrategia_chunking=peticion.estrategia_chunking,
        total=len(resultados),
        resultados=resultados,
        latencia_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


@app.post(
    "/rag",
    response_model=RagResponse,
    tags=["recuperación"],
    summary="Respuesta generada con contexto recuperado de MongoDB",
)
def rag(peticion: RagRequest, servicios: Servicios = Depends(obtener_servicios)) -> RagResponse:
    """Recupera contexto, arma el prompt y pide la respuesta al LLM."""
    t0 = time.perf_counter()
    fuentes = _recuperar(
        servicios, peticion.pregunta, peticion.modo, peticion.estrategia_chunking,
        peticion.k, peticion.filtros,
    )
    try:
        respuesta = responder(peticion.pregunta, [f.model_dump() for f in fuentes], servicios.llm)
    except LLMNoConfigurado as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
    except LLMError as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from e
    return RagResponse(
        pregunta=peticion.pregunta,
        respuesta=respuesta,
        fuentes=fuentes,
        estrategia_chunking=peticion.estrategia_chunking,
        modelo_llm=servicios.llm.modelo,
        latencia_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


# --- imágenes y búsqueda multimodal ----------------------------------------
def _buscador(servicios: Servicios):
    if servicios.imagenes is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "La búsqueda de imágenes no está configurada")
    return servicios.imagenes


def _ejecutar_imagenes(accion) -> list[ImagenResultado]:
    """Corre una búsqueda de imágenes y traduce los errores a códigos HTTP."""
    try:
        return [ImagenResultado(**r) for r in accion()]
    except ImagenNoEncontrada as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from e
    except ImagenInvalida as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e)) from e
    except RecuperacionError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
    except PyMongoError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"MongoDB no responde: {e}") from e


@app.post(
    "/search/imagenes",
    response_model=SearchImagenesResponse,
    tags=["recuperación"],
    summary="Busca fotos por texto o por parecido con otra foto del dataset",
)
def search_imagenes(
    peticion: SearchImagenesRequest, servicios: Servicios = Depends(obtener_servicios)
) -> SearchImagenesResponse:
    """Con `consulta` busca texto→imagen; con `imagen_id`, imagen→imagen (CLIP, 512 dim)."""
    t0 = time.perf_counter()
    buscador = _buscador(servicios)
    if peticion.consulta is not None:
        resultados = _ejecutar_imagenes(lambda: buscador.por_texto(peticion.consulta, peticion.k, peticion.id_ciudad))
        tipo = "texto"
    else:
        resultados = _ejecutar_imagenes(lambda: buscador.por_imagen_id(peticion.imagen_id, peticion.k, peticion.id_ciudad))
        tipo = "imagen"
    return SearchImagenesResponse(
        tipo_consulta=tipo, total=len(resultados), resultados=resultados,
        latencia_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


# La subida de archivos necesita python-multipart; sin él, FastAPI no arrancaría.
if importlib.util.find_spec("python_multipart") or importlib.util.find_spec("multipart"):
    from fastapi import File, UploadFile

    @app.post(
        "/search/imagenes/subir",
        response_model=SearchImagenesResponse,
        tags=["recuperación"],
        summary="Busca fotos parecidas a una imagen que subes",
    )
    async def search_imagenes_subir(
        archivo: UploadFile = File(..., description="Imagen JPEG o PNG."),
        k: int = Query(5, ge=1, le=20),
        id_ciudad: str | None = Query(None, pattern=PATRON_OBJECT_ID),
        servicios: Servicios = Depends(obtener_servicios),
    ) -> SearchImagenesResponse:
        t0 = time.perf_counter()
        buscador = _buscador(servicios)
        if archivo.content_type not in TIPOS_IMAGEN:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Sube una imagen JPEG, PNG o WebP")
        contenido = await archivo.read(MAX_BYTES_IMAGEN + 1)
        if len(contenido) > MAX_BYTES_IMAGEN:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "La imagen supera 5 MB")
        resultados = _ejecutar_imagenes(lambda: buscador.por_archivo(contenido, k, id_ciudad))
        return SearchImagenesResponse(
            tipo_consulta="imagen", total=len(resultados), resultados=resultados,
            latencia_ms=round((time.perf_counter() - t0) * 1000, 1),
        )


@app.post(
    "/search/multimodal",
    response_model=MultimodalResponse,
    tags=["recuperación"],
    summary="Una consulta de texto devuelve fragmentos de texto y fotos",
)
def search_multimodal(
    peticion: MultimodalRequest, servicios: Servicios = Depends(obtener_servicios)
) -> MultimodalResponse:
    """Texto→texto (embeddings de MiniLM) y texto→imagen (CLIP) en una sola llamada."""
    t0 = time.perf_counter()
    buscador = _buscador(servicios)
    textos = _recuperar(
        servicios, peticion.consulta, peticion.modo, peticion.estrategia_chunking,
        peticion.k_textos, peticion.filtros,
    )
    id_ciudad = peticion.filtros.id_ciudad if peticion.filtros else None
    imagenes = _ejecutar_imagenes(lambda: buscador.por_texto(peticion.consulta, peticion.k_imagenes, id_ciudad))
    return MultimodalResponse(
        consulta=peticion.consulta, textos=textos, imagenes=imagenes,
        latencia_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
