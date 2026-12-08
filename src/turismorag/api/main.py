"""Aplicación FastAPI de TurismoRAG.

Ejecutar en local:
    uvicorn turismorag.api.main:app --reload --port 8000
Documentación interactiva: http://localhost:8000/docs
"""
from __future__ import annotations

import importlib.util
import logging
import os
import time
from datetime import date, datetime, time as hora, timezone
from pathlib import Path

from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi import Path as Path_
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from bson import ObjectId
from pymongo.errors import DuplicateKeyError, PyMongoError

from .. import __version__, agregaciones, historial
from ..busqueda_imagenes import ImagenInvalida, ImagenNoEncontrada
from ..llm import LLMError, LLMNoConfigurado
from ..rag import responder
from ..retrieval import RecuperacionError
from .dependencias import Servicios, obtener_servicios
from .modelos import (
    PATRON_OBJECT_ID,
    ChunkResultado,
    ConsultaReciente,
    EventoResultado,
    HealthResponse,
    ImagenResultado,
    MultimodalRequest,
    MultimodalResponse,
    RagRequest,
    RagResponse,
    SearchImagenesRequest,
    SearchImagenesResponse,
    SearchRequest,
    PrecioCiudad,
    ResumenCiudad,
    SearchResponse,
    UsuarioCreado,
    UsuarioNuevo,
)

DESCRIPCION = (
    "Sistema RAG sobre información turística de Colombia con MongoDB: "
    "búsqueda vectorial e híbrida, y respuestas generadas por un LLM con el "
    "contexto recuperado."
)

log = logging.getLogger("turismorag.api")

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


def _db(servicios: Servicios):
    return servicios.recuperador.db


def _verificar_usuario(servicios: Servicios, id_usuario: str | None) -> None:
    """404 si se pide registrar el historial de un usuario que no existe."""
    if not id_usuario:
        return
    try:
        existe = historial.existe_usuario(_db(servicios), id_usuario)
    except PyMongoError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"MongoDB no responde: {e}") from e
    if not existe:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No existe el usuario {id_usuario}")


def _registrar(servicios, peticion, endpoint, texto, filtros_modelo, chunks, respuesta, latencia_ms) -> None:
    """Guarda la consulta en el historial. Un fallo al guardar no rompe la respuesta."""
    if not peticion.id_usuario:
        return
    try:
        historial.registrar_consulta(
            _db(servicios), id_usuario=peticion.id_usuario, texto=texto, endpoint=endpoint,
            estrategia=peticion.estrategia_chunking,
            filtros=filtros_modelo.model_dump(mode="json", exclude_none=True) if filtros_modelo else None,
            chunk_ids=[c.chunk_id for c in chunks], respuesta=respuesta, latencia_ms=latencia_ms,
        )
    except PyMongoError as e:
        log.warning("No se pudo registrar la consulta en el historial: %s", e)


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
    _verificar_usuario(servicios, peticion.id_usuario)
    resultados = _recuperar(
        servicios, peticion.consulta, peticion.modo, peticion.estrategia_chunking,
        peticion.k, peticion.filtros,
    )
    latencia = round((time.perf_counter() - t0) * 1000, 1)
    _registrar(servicios, peticion, "/search", peticion.consulta, peticion.filtros, resultados, None, latencia)
    return SearchResponse(
        consulta=peticion.consulta,
        modo=peticion.modo,
        estrategia_chunking=peticion.estrategia_chunking,
        total=len(resultados),
        resultados=resultados,
        latencia_ms=latencia,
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
    _verificar_usuario(servicios, peticion.id_usuario)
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
    latencia = round((time.perf_counter() - t0) * 1000, 1)
    _registrar(servicios, peticion, "/rag", peticion.pregunta, peticion.filtros, fuentes, respuesta, latencia)
    return RagResponse(
        pregunta=peticion.pregunta,
        respuesta=respuesta,
        fuentes=fuentes,
        estrategia_chunking=peticion.estrategia_chunking,
        modelo_llm=servicios.llm.modelo,
        latencia_ms=latencia,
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


# --- usuarios, historial y analítica (Aggregation Framework) ----------------
def _consultar(accion):
    try:
        return accion()
    except PyMongoError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"MongoDB no responde: {e}") from e


@app.post(
    "/usuarios",
    response_model=UsuarioCreado,
    status_code=status.HTTP_201_CREATED,
    tags=["usuarios"],
    summary="Crea un usuario (para guardar su historial de consultas)",
)
def crear_usuario(datos: UsuarioNuevo, servicios: Servicios = Depends(obtener_servicios)) -> UsuarioCreado:
    try:
        nuevo = historial.crear_usuario(_db(servicios), datos.nombre, datos.email, datos.rol)
    except DuplicateKeyError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, "Ya existe un usuario con ese email") from e
    except PyMongoError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"MongoDB no responde: {e}") from e
    return UsuarioCreado(id=str(nuevo))


@app.get(
    "/usuarios/{id_usuario}/historial",
    response_model=list[ConsultaReciente],
    tags=["usuarios"],
    summary="Últimas 20 consultas del usuario (arreglo embebido, una sola lectura)",
)
def historial_usuario(
    id_usuario: str = Path_(..., pattern=PATRON_OBJECT_ID),
    servicios: Servicios = Depends(obtener_servicios),
) -> list[ConsultaReciente]:
    recientes = _consultar(lambda: historial.consultas_recientes(_db(servicios), id_usuario))
    if recientes is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No existe el usuario {id_usuario}")
    return recientes


@app.get(
    "/ciudades/{id_ciudad}/resumen",
    response_model=ResumenCiudad,
    tags=["analítica"],
    summary="Ciudad con sus lugares por tipo, documentos por idioma y eventos ($lookup + $group)",
)
def resumen_ciudad(
    id_ciudad: str = Path_(..., pattern=PATRON_OBJECT_ID),
    servicios: Servicios = Depends(obtener_servicios),
) -> ResumenCiudad:
    r = _consultar(lambda: agregaciones.resumen_ciudad(_db(servicios), ObjectId(id_ciudad)))
    if r is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No existe la ciudad {id_ciudad}")
    return ResumenCiudad(**r)


@app.get(
    "/analitica/precios",
    response_model=list[PrecioCiudad],
    tags=["analítica"],
    summary="Precio promedio, mínimo y máximo de hoteles y restaurantes por ciudad",
)
def precios(
    tipo: Literal["hotel", "restaurante"] | None = Query(None),
    id_ciudad: str | None = Query(None, pattern=PATRON_OBJECT_ID),
    servicios: Servicios = Depends(obtener_servicios),
) -> list[PrecioCiudad]:
    filas = _consultar(lambda: agregaciones.precios(
        _db(servicios), tipo, ObjectId(id_ciudad) if id_ciudad else None))
    return [PrecioCiudad(**f) for f in filas]


@app.get(
    "/eventos",
    response_model=list[EventoResultado],
    tags=["analítica"],
    summary="Eventos entre dos fechas, con el nombre de su ciudad",
)
def eventos(
    desde: date = Query(default_factory=date.today, description="Incluida. Por defecto, hoy."),
    hasta: date | None = Query(None, description="Incluida."),
    limite: int = Query(20, ge=1, le=100),
    servicios: Servicios = Depends(obtener_servicios),
) -> list[EventoResultado]:
    if hasta and desde > hasta:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "desde no puede ser posterior a hasta")
    ini = datetime.combine(desde, hora.min, tzinfo=timezone.utc)
    fin = datetime.combine(hasta, hora.max, tzinfo=timezone.utc) if hasta else None
    filas = _consultar(lambda: agregaciones.eventos(_db(servicios), ini, fin, limite))
    return [EventoResultado(**f) for f in filas]
