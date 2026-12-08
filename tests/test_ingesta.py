"""Pruebas de la construcción de chunks (sin MongoDB ni modelo real)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tests"))

from turismorag.casos_prueba import cargar_ejemplos  # noqa: E402
from turismorag.chunking import TokenizadorRegex  # noqa: E402
from turismorag.ingesta import construir_chunks  # noqa: E402
from turismorag.schemas import DIM_TEXTO, ESTRATEGIAS_CHUNKING, SCHEMAS  # noqa: E402
from validador_local import errores  # noqa: E402


class EmbebedorFalso:
    """Mismo contrato que Embebedor, sin descargar ningún modelo."""

    nombre_corto = "all-MiniLM-L6-v2"

    def codificar(self, textos, lote=64):
        vecs = np.array(
            [np.random.default_rng(abs(hash(t)) % 2**32).normal(size=DIM_TEXTO) for t in textos]
        )
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


DOCS = cargar_ejemplos()["documentos"]


def test_los_chunks_generados_cumplen_el_esquema_de_chunks():
    for doc in DOCS:
        for est in ESTRATEGIAS_CHUNKING:
            chunks = construir_chunks(doc, est, TokenizadorRegex(), EmbebedorFalso())
            assert chunks, f"{doc['titulo']} / {est}: no generó chunks"
            for c in chunks:
                e = errores(c, SCHEMAS["chunks"])
                assert not e, f"{est}: {e}"


def test_los_chunks_heredan_los_metadatos_del_documento():
    doc = DOCS[0]
    c = construir_chunks(doc, "sentence-aware", TokenizadorRegex(), EmbebedorFalso())[0]
    assert c["doc_id"] == doc["_id"]
    assert (c["idioma"], c["fecha"], c["id_ciudad"], c["tipo_documento"]) == (
        doc["idioma"], doc["fecha"], doc["id_ciudad"], doc["tipo"],
    )
    assert c["estrategia_chunking"] == "sentence-aware"


def test_documento_sin_ciudad_guarda_id_ciudad_nulo():
    doc = next(d for d in DOCS if d.get("id_ciudad") is None)
    c = construir_chunks(doc, "fixed-size", TokenizadorRegex(), EmbebedorFalso())[0]
    assert c["id_ciudad"] is None
    assert not errores(c, SCHEMAS["chunks"])


def test_los_indices_de_chunk_son_consecutivos_desde_cero():
    doc = dict(DOCS[0], contenido_texto=" ".join(f"Oración número {i}." for i in range(20)))
    chunks = construir_chunks(doc, "sentence-aware", TokenizadorRegex(), EmbebedorFalso())
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_documento_sin_texto_no_genera_chunks():
    doc = dict(DOCS[0], contenido_texto="")
    assert construir_chunks(doc, "fixed-size", TokenizadorRegex(), EmbebedorFalso()) == []
