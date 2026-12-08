"""Modelos de entrada y salida de la API (Pydantic).

FastAPI los usa para validar las peticiones y para generar la documentación
interactiva en /docs (Swagger) y /redoc.
"""
from __future__ import annotations

from datetime import date, datetime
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
    id_usuario: str | None = Field(
        None, pattern=PATRON_OBJECT_ID,
        description="Si se indica, la consulta se registra en el historial de ese usuario.",
    )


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
    id_usuario: str | None = Field(
        None, pattern=PATRON_OBJECT_ID,
        description="Si se indica, la consulta se registra en el historial de ese usuario.",
    )


class RagResponse(BaseModel):
    pregunta: str
    respuesta: str
    fuentes: list[ChunkResultado]
    estrategia_chunking: Estrategia
    modelo_llm: str
    latencia_ms: float


class ImagenResultado(BaseModel):
    imagen_id: str
    ruta_archivo: str
    url: str = Field(..., description="Ruta para descargar la foto desde esta API.")
    descripcion: str
    licencia: str
    autor: str | None = None
    etiquetas: list[str] = []
    id_ciudad: str
    ciudad: str | None = None
    puntaje: float


class SearchImagenesRequest(BaseModel):
    """Busca imágenes por texto (`consulta`) o por parecido con otra ya guardada (`imagen_id`)."""

    consulta: str | None = Field(None, min_length=1, max_length=300)
    imagen_id: str | None = Field(None, pattern=PATRON_OBJECT_ID)
    k: int = Field(5, ge=1, le=20)
    id_ciudad: str | None = Field(None, pattern=PATRON_OBJECT_ID)

    @model_validator(mode="after")
    def _una_sola_forma(self) -> "SearchImagenesRequest":
        if (self.consulta is None) == (self.imagen_id is None):
            raise ValueError("Indica exactamente uno: consulta (texto) o imagen_id")
        return self


class SearchImagenesResponse(BaseModel):
    tipo_consulta: Literal["texto", "imagen"]
    total: int
    resultados: list[ImagenResultado]
    latencia_ms: float


class MultimodalRequest(BaseModel):
    """Una consulta de texto que devuelve a la vez fragmentos de texto y fotos."""

    consulta: str = Field(..., min_length=1, max_length=300)
    modo: Modo = "hibrida"
    estrategia_chunking: Estrategia = "sentence-aware"
    k_textos: int = Field(5, ge=1, le=20)
    k_imagenes: int = Field(3, ge=1, le=20)
    filtros: Filtros | None = None


class MultimodalResponse(BaseModel):
    consulta: str
    textos: list[ChunkResultado]
    imagenes: list[ImagenResultado]
    latencia_ms: float


class HealthResponse(BaseModel):
    estado: Literal["ok"]
    version: str


# --- usuarios, historial y analítica ---------------------------------------
class UsuarioNuevo(BaseModel):
    nombre: str = Field(..., min_length=1, max_length=100)
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    rol: Literal["turista", "analista", "administrador"] = "turista"


class UsuarioCreado(BaseModel):
    id: str


class ConsultaReciente(BaseModel):
    id_consulta: str
    texto_pregunta: str
    fecha: datetime


class PrecioCiudad(BaseModel):
    ciudad: str
    tipo: str
    total: int
    precio_promedio: float
    minimo: float
    maximo: float


class EventoResultado(BaseModel):
    nombre: str
    tipo_evento: str
    ciudad: str
    fecha_inicio: datetime
    fecha_fin: datetime | None = None
    precio_entrada: float | None = None


class ResumenCiudad(BaseModel):
    id: str
    nombre: str
    departamento: str
    pais: str
    poblacion: int | None = None
    lugares_por_tipo: list[dict]
    documentos_por_idioma: list[dict]
    eventos: list[dict]
