"""Las consultas del experimento deben apuntar a documentos que contienen su respuesta."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
CONSULTAS = RAIZ / "consultas" / "consultas_chunking.json"
DOCUMENTOS = RAIZ / "data" / "documentos.json"

pytestmark = pytest.mark.skipif(not DOCUMENTOS.exists(), reason="falta data/documentos.json")


def cargar():
    consultas = json.loads(CONSULTAS.read_text(encoding="utf-8"))["consultas"]
    docs = {d["_id"]["$oid"]: d for d in json.loads(DOCUMENTOS.read_text(encoding="utf-8"))}
    return consultas, docs


def test_toda_consulta_tiene_documento_esperado_que_existe():
    consultas, docs = cargar()
    assert len(consultas) == 10
    for q in consultas:
        assert q["doc_id_esperado"] in docs, q["id"]
        assert docs[q["doc_id_esperado"]]["titulo"] == q["titulo_doc_esperado"], q["id"]
        for otro in q.get("docs_relevantes", []):
            assert otro in docs, q["id"]


def test_el_documento_esperado_esta_en_el_idioma_del_filtro_y_contiene_la_evidencia():
    consultas, docs = cargar()
    for q in consultas:
        doc = docs[q["doc_id_esperado"]]
        assert doc["idioma"] == q["filtros"]["idioma"] == q["idioma"], q["id"]
        texto = doc["contenido_texto"].lower()
        for frase in q["evidencia"]:
            assert frase.lower() in texto, f"{q['id']}: «{frase}» no aparece en {doc['titulo']}"
