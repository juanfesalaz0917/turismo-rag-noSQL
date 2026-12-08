"""Pruebas de la demostración (la API se simula)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag.dataset.construir import oid_estable  # noqa: E402
from turismorag.demo import ErrorApi, ejecutar, informe_markdown, preparar_cuerpo  # noqa: E402

CONSULTAS = json.loads((RAIZ / "consultas" / "demo_consultas.json").read_text(encoding="utf-8"))["consultas"]
CHUNK = {"titulo": "Metrocable de Medellín", "chunk_texto": "Es un sistema de teleféricos. " * 20, "puntaje": 0.81}
IMAGEN = {"descripcion": "Valle de Cocora", "ruta_archivo": "data/imagenes/valle_cocora.jpg",
          "ciudad": "Salento", "puntaje": 0.93, "licencia": "CC BY-SA 4.0"}


def api_falsa(base, ruta, cuerpo):
    if ruta == "/rag":
        return {"respuesta": "Es un teleférico.", "modelo_llm": "openai/gpt-oss-20b", "fuentes": [CHUNK], "latencia_ms": 900.0}
    if ruta == "/search":
        return {"resultados": [CHUNK], "latencia_ms": 50.0}
    if ruta == "/search/imagenes":
        return {"resultados": [IMAGEN], "latencia_ms": 70.0}
    return {"textos": [CHUNK], "imagenes": [IMAGEN], "latencia_ms": 120.0}


def test_la_demo_son_5_consultas_que_cubren_las_modalidades():
    assert len(CONSULTAS) == 5
    modalidades = " ".join(q["modalidad"] for q in CONSULTAS)
    for m in ("texto→texto", "texto→imagen", "imagen→imagen", "multimodal"):
        assert m in modalidades
    assert {q["endpoint"] for q in CONSULTAS} == {"/rag", "/search", "/search/imagenes", "/search/multimodal"}


def test_imagen_de_se_traduce_al_id_estable():
    q = next(q for q in CONSULTAS if q.get("imagen_de"))
    assert preparar_cuerpo(q)["imagen_id"] == str(oid_estable("img:valle_cocora.jpg"))
    assert "imagen_de" not in preparar_cuerpo(q)


def test_ejecutar_y_armar_el_informe():
    resultados = ejecutar("http://api", CONSULTAS, llamar=api_falsa)
    assert [r["id"] for r in resultados] == ["D1", "D2", "D3", "D4", "D5"] and not any(r["error"] for r in resultados)
    md = informe_markdown(resultados)
    for esperado in ("D1 · texto→texto (RAG)", "Es un teleférico.", "![Valle de Cocora](../data/imagenes/valle_cocora.jpg)",
                     "**Imágenes:**", "similitud 0.930"):
        assert esperado in md
    assert "…" in md  # los fragmentos largos se acortan


def test_un_error_de_la_api_no_detiene_las_demas():
    def a_veces_falla(base, ruta, cuerpo):
        if ruta == "/rag":
            raise ErrorApi("HTTP 503 en /rag: falta GROQ_API_KEY")
        return api_falsa(base, ruta, cuerpo)

    resultados = ejecutar("http://api", CONSULTAS, llamar=a_veces_falla)
    assert resultados[0]["error"] and not any(r["error"] for r in resultados[1:])
    assert "⚠️ **Error:** HTTP 503" in informe_markdown(resultados)
