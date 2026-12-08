"""Pruebas de las métricas del experimento de chunking (sin MongoDB ni modelos)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turismorag.evaluacion import (  # noqa: E402
    ejecutar_experimento, evaluar_resultados, informe_markdown, promediar, relevantes,
)

Q = {"id": "Q01", "pregunta": "¿Quién fundó Cartagena?", "tipo_pregunta": "dato_puntual",
     "filtros": {"idioma": "es"}, "doc_id_esperado": "A", "evidencia": ["1533", "Pedro de Heredia"]}


def r(doc, texto="relleno", titulo=None):
    return {"doc_id": doc, "chunk_texto": texto, "titulo": titulo or doc}


def test_acierto_en_primer_lugar():
    m = evaluar_resultados(Q, [r("A", "Fundada en 1533 por Pedro de Heredia"), r("B"), r("C")], k=3)
    assert m == {"hit": 1.0, "mrr": 1.0, "precision": pytest.approx(1 / 3), "recall": 1.0, "evidencia": 1.0}


def test_acierto_en_tercer_lugar_baja_el_mrr():
    m = evaluar_resultados(Q, [r("B"), r("C"), r("A")], k=3)
    assert m["hit"] == 1.0 and m["mrr"] == pytest.approx(1 / 3)


def test_fallo_total():
    m = evaluar_resultados(Q, [r("B"), r("C")], k=2)
    assert m == {"hit": 0.0, "mrr": 0.0, "precision": 0.0, "recall": 0.0, "evidencia": 0.0}


def test_solo_cuentan_los_k_primeros():
    assert evaluar_resultados(Q, [r("B"), r("A")], k=1)["hit"] == 0.0


def test_la_evidencia_es_parcial_e_ignora_mayusculas_y_saltos_de_linea():
    m = evaluar_resultados(Q, [r("A", "fundada en 1533\npor otro")], k=1)
    assert m["evidencia"] == 0.5
    assert evaluar_resultados(Q, [r("A", "PEDRO DE\nHEREDIA y 1533")], k=1)["evidencia"] == 1.0


def test_recall_con_varios_documentos_relevantes():
    q = {**Q, "docs_relevantes": ["A", "B", "C", "D"]}
    assert relevantes(q) == ["A", "B", "C", "D"]
    m = evaluar_resultados(q, [r("A"), r("B"), r("X"), r("A")], k=4)
    assert m["recall"] == 0.5 and m["precision"] == 0.75


def test_ejecutar_experimento_calienta_mide_y_pasa_los_filtros():
    llamadas, reloj_val = [], iter(x * 0.01 for x in range(1000))

    def buscar(pregunta, modo, estrategia, k, filtros):
        llamadas.append((modo, estrategia, k, filtros))
        return [r("A", "1533 Pedro de Heredia")] if estrategia == "fixed-size" else [r("B")]

    filas = ejecutar_experimento(buscar, [Q], ["fixed-size", "sentence-aware"], ["hibrida"],
                                 k=2, repeticiones=2, reloj=lambda: next(reloj_val))
    assert len(filas) == 2 and len(llamadas) == 2 * (1 + 2)  # calentamiento + 2 repeticiones
    assert llamadas[0] == ("hibrida", "fixed-size", 2, {"idioma": "es"})
    fijo, oraciones = filas
    assert fijo["hit"] == 1.0 and oraciones["hit"] == 0.0
    assert fijo["latencia_ms"] == pytest.approx(10.0)
    assert fijo["documentos_recuperados"] == ["A"]


def test_promedios_e_informe():
    filas = [
        {"id": "Q1", "tipo_pregunta": "dato_puntual", "estrategia": "fixed-size", "modo": "hibrida",
         "hit": 1.0, "mrr": 1.0, "precision": 0.4, "recall": 1.0, "evidencia": 1.0, "latencia_ms": 100.0},
        {"id": "Q2", "tipo_pregunta": "sintesis", "estrategia": "fixed-size", "modo": "hibrida",
         "hit": 0.0, "mrr": 0.0, "precision": 0.0, "recall": 0.0, "evidencia": 0.0, "latencia_ms": 200.0},
    ]
    p = promediar(filas)
    assert p == [{"estrategia": "fixed-size", "modo": "hibrida", "consultas": 2, "hit": 0.5, "mrr": 0.5,
                  "precision": 0.2, "recall": 0.5, "evidencia": 0.5, "latencia_ms": 150.0}]
    md = informe_markdown(filas, k=5, repeticiones=3)
    assert "# Experimento de chunking" in md and "fixed-size" in md and "sintesis" in md


def test_tabla_estadisticas_incluye_cada_estrategia():
    from turismorag.evaluacion import tabla_estadisticas

    filas = [
        {"estrategia": "fixed-size", "chunks": 10, "tokens_promedio": 240.5, "caracteres_promedio": 880.0},
        {"estrategia": "sentence-aware", "chunks": 16, "tokens_promedio": 170.0, "caracteres_promedio": 600.2},
    ]
    tabla = tabla_estadisticas(filas)
    assert "fixed-size" in tabla and "sentence-aware" in tabla
    assert "| 16 |" in tabla and tabla.count("\n") == 4
