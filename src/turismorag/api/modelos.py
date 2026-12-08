"""Modelos de entrada y salida de la API (Pydantic).

FastAPI los usa para validar las peticiones y para generar la documentación
interactiva en /docs (Swagger) y /redoc.
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..schemas import ESTRATEGIAS_CHUNKING, IDIOMAS, TIPOS_DOCUMENTO

Estrategia = Literal[tuple(ESTRATEGIAS_CHUNKING)]  # type: ignore[valid-type]
Idioma = Literal[tuple(IDIOMAS)]  # type: ignore[valid-type]
TipoDocumento = Literal[tuple(TIPOS_DOCUMENTO)]  # type: ignore[valid-type]
Modo = Literal["vectorial", "hibrida"]

PATRON_OBJECT_ID = r"^[0-9a-fA-F]{24}$"


class Filtros(BaseModel):
    """Filtros por metadatos. Se aplican DENTRO del índice vectorial."""

    idioma: Idioma | None = Field(None, description="Idioma del documento: es o en.")
    tipo_documento: TipoDocumento | None = Field(
        None, description="noticia, guia, articulo o reporte."
    )
    id_ciudad: str | None = Field(
        None, pattern=PATRON_OBJECT_ID, description="ObjectId (24 hex) de la ciudad."
    )
    fecha_desde: date | None = Field(None, description="Incluida. Formato AAAA-MM-DD.")
    fecha_hasta: date | None = Field(None, description="Incluida. Formato AAAA-MM-DD.")

    @model_validator(mode="after")
    def _rango_de_fechas(self) -> "Filtros":
        if self.fecha_desde and self.fecha_hasta and self.fecha_desde > self.fecha_hasta:
            raise ValueError("fecha_desde no puede ser posterior a fecha_hasta")
        return self


class SearchRequest(BaseModel):
    consulta: str = Field(..., min_length=1, max_length=1000)
    modo: Modo = Field(
        "hibrida",
        description="vectorial: solo $vectorSearch. hibrida: vectorial + texto, fusionados.",
    )
    estrategia_chunking: Estrategia = "sentence-aware"
    k: int = Field(5, ge=1, le=20, description="Número de chunks a devolver.")
    filtros: Filtros | None = None


class ChunkResultado(BaseModel):
    chunk_id: str
    doc_id: str
    titulo: str | None = None
    chunk_texto: str
    puntaje: float
    estrategia_chunking: Estrategia
    idioma: Idioma | None = None
    fecha: date | None = None


class SearchResponse(BaseModel):
    consulta: str
    modo: Modo
    estrategia_chunking: Estrategia
    total: int
    resultados: list[ChunkResultado]
    latencia_ms: float


class RagRequest(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=1000)
    modo: Modo = "hibrida"
    estrategia_chunking: Estrategia = "sentence-aware"
    k: int = Field(5, ge=1, le=10, description="Chunks de contexto para el LLM.")
    filtros: Filtros | None = None


class RagResponse(BaseModel):
    pregunta: str
    respuesta: str
    fuentes: list[ChunkResultado]
    estrategia_chunking: Estrategia
    modelo_llm: str
    latencia_ms: float


class HealthResponse(BaseModel):
    estado: Literal["ok"]
    version: str
