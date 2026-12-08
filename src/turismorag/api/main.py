"""Aplicación FastAPI de TurismoRAG.

Ejecutar en local:
    uvicorn turismorag.api.main:app --reload --port 8000
Documentación interactiva: http://localhost:8000/docs
"""
from __future__ import annotations

import time

from fastapi import Depends, FastAPI, HTTPException, status
from pymongo.errors import PyMongoError

from .. import __version__
from ..llm import LLMError, LLMNoConfigurado
from ..rag import responder
from ..retrieval import RecuperacionError
from .dependencias import Servicios, obtener_servicios
from .modelos import (
    ChunkResultado,
    HealthResponse,
    RagRequest,
    RagResponse,
    SearchRequest,
    SearchResponse,
)

DESCRIPCION = (
    "Sistema RAG sobre información turística de Colombia con MongoDB: "
    "búsqueda vectorial e híbrida, y respuestas generadas por un LLM con el "
    "contexto recuperado."
)

app = FastAPI(title="TurismoRAG API", version=__version__, description=DESCRIPCION)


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
