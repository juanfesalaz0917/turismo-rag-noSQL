"""Aplicación FastAPI de TurismoRAG.

Ejecutar en local:
    uvicorn turismorag.api.main:app --reload --port 8000
Documentación interactiva: http://localhost:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, status

from .. import __version__
from .modelos import HealthResponse, RagRequest, RagResponse, SearchRequest, SearchResponse

DESCRIPCION = (
    "Sistema RAG sobre información turística de Colombia con MongoDB: "
    "búsqueda vectorial e híbrida, y respuestas generadas por un LLM con el "
    "contexto recuperado."
)

app = FastAPI(title="TurismoRAG API", version=__version__, description=DESCRIPCION)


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
def search(peticion: SearchRequest) -> SearchResponse:
    """Devuelve los k chunks más cercanos a la consulta, con filtros por metadatos."""
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "/search aún no está implementado")


@app.post(
    "/rag",
    response_model=RagResponse,
    tags=["recuperación"],
    summary="Respuesta generada con contexto recuperado de MongoDB",
)
def rag(peticion: RagRequest) -> RagResponse:
    """Recupera contexto, arma el prompt y pide la respuesta al LLM."""
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "/rag aún no está implementado")
