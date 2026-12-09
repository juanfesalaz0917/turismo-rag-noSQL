"""Pruebas de la evaluación de respuestas del LLM (sin MongoDB ni Groq)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bson import ObjectId  # noqa: E402

from turismorag.evaluacion_llm import (  # noqa: E402
    USUARIO_EVALUADOR, JuicioInvalido, con_reintentos, documentos_mongo, ejecutar_evaluacion, parsear_juicio,
    pipeline_corrida, promediar_llm, puntajes,
)
from turismorag.llm import LLMError  # noqa: E402
from turismorag.rag import SIN_CONTEXTO  # noqa: E402

JUICIO = {
    "afirmaciones": [{"afirmacion": "Se fundó en 1533", "soportada": True},
                     {"afirmacion": "La fundó Pedro de Heredia", "soportada": True},
                     {"afirmacion": "Tiene 2 millones de habitantes", "soportada": False}],
    "relevancia": 1,
    "motivo_relevancia": "contesta",
    "puntos_esperados": [{"punto": "1533", "en_contexto": True, "en_respuesta": True},
                         {"punto": "Pedro de Heredia", "en_contexto": True, "en_respuesta": False}],
}
Q = {"id": "Q01", "pregunta": "¿Quién fundó Cartagena?", "tipo_pregunta": "dato_puntual",
     "filtros": {"idioma": "es"}, "respuesta_esperada": "En 1533, Pedro de Heredia."}


class LLMFalso:
    def __init__(self, respuestas, modelo="falso"):
        self.respuestas = list(respuestas)
        self.modelo = modelo
        self.llamadas = []

    def generar(self, mensajes, **kwargs):
        self.llamadas.append(mensajes)
        r = self.respuestas.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def fuente(n):
    return {"chunk_id": str(ObjectId()), "doc_id": "A", "titulo": f"Doc {n}", "chunk_texto": f"texto {n}"}


def test_puntajes_a_partir_del_detalle():
    assert puntajes(JUICIO) == {"faithfulness": pytest.approx(0.667), "answer_relevancy": 1.0,
                                "context_recall": 1.0, "exactitud": 0.5}


def test_respuesta_sin_afirmaciones_es_fiel():
    j = dict(JUICIO, afirmaciones=[])
    assert puntajes(j)["faithfulness"] == 1.0


def test_parsear_tolera_bloque_de_codigo_y_redondea_relevancia():
    j = parsear_juicio("```json\n" + json.dumps(dict(JUICIO, relevancia=0.8)) + "\n```")
    assert j["relevancia"] == 0.75


@pytest.mark.parametrize("texto", [
    "no hay json",
    "{malo",
    json.dumps({"afirmaciones": [], "relevancia": 1}),
    json.dumps(dict(JUICIO, puntos_esperados=[])),
    json.dumps(dict(JUICIO, relevancia="alta")),
    json.dumps(dict(JUICIO, afirmaciones=[{"afirmacion": "x", "soportada": "sí"}])),
])
def test_parsear_rechaza_juicios_mal_formados(texto):
    with pytest.raises(JuicioInvalido):
        parsear_juicio(texto)


def test_reintenta_solo_con_limite_de_tasa():
    esperas = []
    llm = LLMFalso([LLMError("Error code: 429 rate limit"), "ok"])
    assert con_reintentos(lambda: llm.generar([]), dormir=esperas.append) == "ok"
    assert esperas == [10.0]
    otro = LLMFalso([LLMError("Error code: 500")])
    with pytest.raises(LLMError):
        con_reintentos(lambda: otro.generar([]), dormir=esperas.append)


def test_ejecutar_evaluacion_genera_y_juzga_por_estrategia():
    generador = LLMFalso(["Respuesta A", "Respuesta B"])
    juez = LLMFalso(["basura", json.dumps(JUICIO), json.dumps(JUICIO)])  # el primer juicio se reintenta
    pedidos = []

    def buscar(pregunta, modo, estrategia, k, filtros):
        pedidos.append((estrategia, modo, k, filtros))
        return [fuente(1), fuente(2)]

    filas = ejecutar_evaluacion([Q], ["fixed-size", "sentence-aware"], buscar, generador, juez,
                                k=2, progreso=None, dormir=lambda s: None)
    assert pedidos == [("fixed-size", "hibrida", 2, {"idioma": "es"}),
                       ("sentence-aware", "hibrida", 2, {"idioma": "es"})]
    assert [f["respuesta"] for f in filas] == ["Respuesta A", "Respuesta B"]
    assert filas[0]["exactitud"] == 0.5 and len(filas[0]["chunk_ids"]) == 2
    # el juez ve la respuesta esperada y la generada
    assert "Pedro de Heredia" in juez.llamadas[1][1]["content"] and "Respuesta A" in juez.llamadas[1][1]["content"]


def test_sin_contexto_no_llama_al_generador():
    generador = LLMFalso([])
    juez = LLMFalso([json.dumps(dict(JUICIO, afirmaciones=[]))])
    filas = ejecutar_evaluacion([Q], ["fixed-size"], lambda *a, **kw: [], generador, juez, progreso=None)
    assert filas[0]["respuesta"] == SIN_CONTEXTO and generador.llamadas == []


def test_promedio_por_estrategia():
    filas = [dict(estrategia="a", faithfulness=1.0, answer_relevancy=1.0, context_recall=1.0,
                  exactitud=1.0, latencia_ms=10.0),
             dict(estrategia="a", faithfulness=0.0, answer_relevancy=0.5, context_recall=0.5,
                  exactitud=0.0, latencia_ms=20.0)]
    (p,) = promediar_llm(filas)
    assert p == {"estrategia": "a", "consultas": 2, "faithfulness": 0.5, "answer_relevancy": 0.75,
                 "context_recall": 0.75, "exactitud": 0.5, "latencia_ms": 15.0}


def test_documentos_mongo_cumplen_los_validadores():
    from validador_local import errores
    from turismorag.schemas import SCHEMAS

    fila = {"id": "Q01", "tipo_pregunta": "dato_puntual", "pregunta": Q["pregunta"], "estrategia": "fixed-size",
            "modo": "hibrida", "k": 5, "filtros": {"idioma": "es"}, "respuesta": "En 1533.",
            "chunk_ids": [str(ObjectId())], "latencia_ms": 812.5, "juicio": JUICIO, **puntajes(JUICIO)}
    consulta, evaluacion = documentos_mongo(fila, ObjectId(), "2026-12-08T00:00:00Z", "gen", "juez",
                                            datetime.now(timezone.utc))
    evaluacion["id_consulta"] = ObjectId()
    assert errores(consulta, SCHEMAS["consultas"]) == []
    assert errores(evaluacion, SCHEMAS["evaluaciones"]) == []
    assert errores(USUARIO_EVALUADOR, SCHEMAS["usuarios"]) == []


def test_pipeline_une_evaluaciones_con_consultas():
    p = pipeline_corrida("c1")
    assert p[0] == {"$match": {"corrida": "c1"}}
    assert p[1]["$lookup"]["from"] == "consultas"
