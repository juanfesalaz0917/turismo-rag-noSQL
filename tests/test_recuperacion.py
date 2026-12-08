"""Pruebas de la recuperación (con una base de datos falsa: no necesita MongoDB)."""
from __future__ import annotations

import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from bson import ObjectId
from pymongo.errors import OperationFailure

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag.retrieval import (  # noqa: E402
    Recuperador,
    RecuperacionError,
    condiciones,
    fusion_rrf,
)


def chunk(n, doc, texto="texto", est="sentence-aware"):
    return {
        "_id": ObjectId(f"{n:024x}"), "doc_id": doc, "chunk_texto": texto,
        "estrategia_chunking": est, "idioma": "es",
        "fecha": datetime(2026, 3, 15, tzinfo=timezone.utc), "puntaje": 0.5,
    }


class ColeccionFalsa:
    def __init__(self, respuestas=None, error=None):
        self.respuestas = list(respuestas or [])
        self.error = error
        self.pipelines = []

    def aggregate(self, pipeline):
        self.pipelines.append(pipeline)
        if self.error:
            raise self.error
        return self.respuestas.pop(0)

    def find(self, filtro, proyeccion=None):
        return self.respuestas


class BDFalsa:
    def __init__(self, chunks, documentos=()):
        self.chunks = chunks
        self.documentos = ColeccionFalsa()
        self.documentos.respuestas = list(documentos)


class EmbebedorFalso:
    def codificar(self, textos):
        return np.ones((len(textos), 384)) / np.sqrt(384)


DOC1, DOC2 = ObjectId(f"{101:024x}"), ObjectId(f"{102:024x}")


# --- filtros --------------------------------------------------------------
def test_condiciones_siempre_filtran_por_estrategia():
    assert condiciones("fixed-size") == [{"estrategia_chunking": "fixed-size"}]


def test_condiciones_con_todos_los_filtros():
    ciudad = "6612a1b2c3d4e5f6a7b8c9d0"
    c = condiciones("sentence-aware", {
        "idioma": "en", "tipo_documento": "noticia", "id_ciudad": ciudad,
        "fecha_desde": date(2024, 1, 1), "fecha_hasta": date(2024, 12, 31),
    })
    assert {"idioma": "en"} in c and {"tipo_documento": "noticia"} in c
    assert {"id_ciudad": ObjectId(ciudad)} in c
    assert {"fecha": {"$gte": datetime(2024, 1, 1, tzinfo=timezone.utc)}} in c
    # fecha_hasta es inclusive: se filtra por < al inicio del día siguiente
    assert {"fecha": {"$lt": datetime(2025, 1, 1, tzinfo=timezone.utc)}} in c


# --- fusión RRF -----------------------------------------------------------
def test_rrf_premia_lo_que_aparece_en_ambas_listas():
    a, b, c = chunk(1, DOC1), chunk(2, DOC1), chunk(3, DOC2)
    fusion = fusion_rrf([[a, b], [c, b]], k=3)
    assert [x["_id"] for x in fusion][0] == b["_id"]  # está en las dos listas
    assert fusion[0]["puntaje"] == pytest.approx(1 / 62 + 1 / 62)


def test_rrf_recorta_a_k_y_no_duplica():
    a, b, c = chunk(1, DOC1), chunk(2, DOC1), chunk(3, DOC2)
    fusion = fusion_rrf([[a, b, c], [a, b, c]], k=2)
    assert [x["_id"] for x in fusion] == [a["_id"], b["_id"]]


# --- Recuperador ----------------------------------------------------------
def test_busqueda_vectorial_arma_el_pipeline_esperado():
    col = ColeccionFalsa([[chunk(1, DOC1, "Plaza Botero")]])
    bd = BDFalsa(col, documentos=[{"_id": DOC1, "titulo": "Guía de Medellín"}])
    r = Recuperador(bd, EmbebedorFalso()).buscar(
        "esculturas", modo="vectorial", estrategia="sentence-aware", k=3, filtros={"idioma": "es"},
    )
    vs = col.pipelines[0][0]["$vectorSearch"]
    assert vs["index"] == "idx_vector_chunks" and vs["path"] == "embedding"
    assert vs["limit"] == 3 and vs["numCandidates"] >= 100 and len(vs["queryVector"]) == 384
    assert vs["filter"] == {"$and": [{"estrategia_chunking": "sentence-aware"}, {"idioma": "es"}]}
    assert col.pipelines[0][-1] == {"$project": {"embedding": 0}}
    assert len(col.pipelines) == 1  # modo vectorial: no usa $text
    assert r[0]["titulo"] == "Guía de Medellín" and r[0]["fecha"] == date(2026, 3, 15)
    assert r[0]["chunk_id"] == str(ObjectId(f"{1:024x}")) and r[0]["doc_id"] == str(DOC1)


def test_busqueda_hibrida_fusiona_vectorial_y_texto():
    vectorial = [chunk(1, DOC1), chunk(2, DOC1)]
    texto = [chunk(2, DOC1), chunk(3, DOC2)]
    col = ColeccionFalsa([vectorial, texto])
    bd = BDFalsa(col, documentos=[{"_id": DOC1, "titulo": "A"}, {"_id": DOC2, "titulo": "B"}])
    r = Recuperador(bd, EmbebedorFalso()).buscar(
        "Plaza Botero", modo="hibrida", k=2, filtros={"idioma": "en"},
    )
    assert "$vectorSearch" in col.pipelines[0][0]
    match = col.pipelines[1][0]["$match"]["$and"]
    assert match[0] == {"$text": {"$search": "Plaza Botero", "$language": "english"}}
    assert {"estrategia_chunking": "sentence-aware"} in match
    assert len(r) == 2 and r[0]["chunk_id"] == str(ObjectId(f"{2:024x}"))  # el que está en ambas


def test_sin_resultados_no_consulta_titulos():
    bd = BDFalsa(ColeccionFalsa([[]]))
    assert Recuperador(bd, EmbebedorFalso()).buscar("x", modo="vectorial") == []


def test_indice_ausente_se_reporta_como_recuperacion_error():
    bd = BDFalsa(ColeccionFalsa(error=OperationFailure("index not found")))
    with pytest.raises(RecuperacionError, match="idx_vector_chunks"):
        Recuperador(bd, EmbebedorFalso()).buscar("x", modo="vectorial")


def test_modo_invalido():
    with pytest.raises(ValueError):
        Recuperador(BDFalsa(ColeccionFalsa()), EmbebedorFalso()).buscar("x", modo="otro")
