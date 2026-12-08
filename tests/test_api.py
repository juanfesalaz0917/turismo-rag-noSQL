"""Pruebas de la API que no necesitan MongoDB ni el LLM."""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from turismorag.api.dependencias import Servicios, obtener_servicios  # noqa: E402
from turismorag.api.main import app  # noqa: E402
from turismorag.llm import LLMError, LLMNoConfigurado  # noqa: E402
from turismorag.retrieval import RecuperacionError  # noqa: E402

cliente = TestClient(app)


@pytest.fixture(autouse=True)
def aislar_servicios():
    """FastAPI resuelve las dependencias aun si la petición es inválida: así las
    pruebas nunca crean el cliente real de MongoDB con el .env de quien las corre."""
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(RecuperadorFalso(), LLMFalso())
    yield
    app.dependency_overrides.clear()


def test_health():
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok"


def test_search_rechaza_consulta_vacia():
    assert cliente.post("/search", json={"consulta": ""}).status_code == 422


def test_search_rechaza_estrategia_inventada():
    r = cliente.post("/search", json={"consulta": "museos", "estrategia_chunking": "otra"})
    assert r.status_code == 422


def test_search_rechaza_rango_de_fechas_invertido():
    filtros = {"fecha_desde": "2025-01-01", "fecha_hasta": "2024-01-01"}
    assert cliente.post("/search", json={"consulta": "x", "filtros": filtros}).status_code == 422


def test_rag_rechaza_id_ciudad_invalido():
    r = cliente.post("/rag", json={"pregunta": "x", "filtros": {"id_ciudad": "no-es-oid"}})
    assert r.status_code == 422


def test_openapi_documenta_los_endpoints():
    rutas = cliente.get("/openapi.json").json()["paths"]
    assert "/search" in rutas and "/rag" in rutas and "/health" in rutas


# --- endpoints con servicios falsos ---------------------------------------
RESULTADO = {
    "chunk_id": "a" * 24, "doc_id": "b" * 24, "titulo": "Guía", "chunk_texto": "Plaza Botero.",
    "puntaje": 0.9, "estrategia_chunking": "fixed-size", "idioma": "es", "fecha": None,
}


class RecuperadorFalso:
    def __init__(self, resultados=None, error=None):
        self.resultados, self.error, self.llamadas = resultados or [], error, []

    def buscar(self, consulta, **kw):
        self.llamadas.append((consulta, kw))
        if self.error:
            raise self.error
        return self.resultados


class LLMFalso:
    modelo = "modelo-falso"

    def __init__(self, error=None):
        self.error = error

    def generar(self, mensajes, **kw):
        if self.error:
            raise self.error
        return "Tiene esculturas [1]"


def con_servicios(recuperador, llm=None):
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(recuperador, llm or LLMFalso())


def test_search_devuelve_resultados_y_pasa_los_filtros():
    rec = RecuperadorFalso([RESULTADO])
    con_servicios(rec)
    r = cliente.post("/search", json={
        "consulta": "esculturas", "estrategia_chunking": "fixed-size", "k": 3,
        "filtros": {"idioma": "es", "fecha_desde": "2024-01-01"},
    })
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["total"] == 1 and cuerpo["resultados"][0]["titulo"] == "Guía"
    consulta, kw = rec.llamadas[0]
    assert consulta == "esculturas" and kw["estrategia"] == "fixed-size" and kw["k"] == 3
    assert kw["filtros"]["idioma"] == "es" and str(kw["filtros"]["fecha_desde"]) == "2024-01-01"
    assert kw["modo"] == "hibrida"  # valor por defecto


def test_search_indice_no_listo_responde_503():
    con_servicios(RecuperadorFalso(error=RecuperacionError("índice no listo")))
    r = cliente.post("/search", json={"consulta": "x"})
    assert r.status_code == 503 and "índice" in r.json()["detail"]


def test_rag_responde_con_fuentes_y_modelo():
    con_servicios(RecuperadorFalso([RESULTADO]))
    r = cliente.post("/rag", json={"pregunta": "¿Qué hay en Plaza Botero?"})
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["respuesta"] == "Tiene esculturas [1]"
    assert cuerpo["modelo_llm"] == "modelo-falso" and len(cuerpo["fuentes"]) == 1


def test_rag_sin_contexto_no_inventa():
    con_servicios(RecuperadorFalso([]), LLMFalso(error=AssertionError("no debe llamarse")))
    r = cliente.post("/rag", json={"pregunta": "algo sin datos"})
    assert r.status_code == 200 and "No encontré información" in r.json()["respuesta"]


def test_rag_sin_api_key_responde_503():
    con_servicios(RecuperadorFalso([RESULTADO]), LLMFalso(error=LLMNoConfigurado("falta GROQ_API_KEY")))
    r = cliente.post("/rag", json={"pregunta": "x"})
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]


def test_rag_falla_del_llm_responde_502():
    con_servicios(RecuperadorFalso([RESULTADO]), LLMFalso(error=LLMError("groq caído")))
    assert cliente.post("/rag", json={"pregunta": "x"}).status_code == 502
