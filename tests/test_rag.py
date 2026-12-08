"""Pruebas del prompt RAG y del cliente de Groq (sin red)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag.llm import ClienteGroq, LLMError, LLMNoConfigurado  # noqa: E402
from turismorag.rag import SIN_CONTEXTO, construir_mensajes, responder  # noqa: E402

FUENTES = [
    {"titulo": "Guía de Medellín", "chunk_texto": "Plaza Botero tiene 23 esculturas."},
    {"titulo": None, "chunk_texto": "El Museo de Antioquia queda al lado."},
]


class LLMFalso:
    modelo = "falso"

    def __init__(self):
        self.llamadas = []

    def generar(self, mensajes, **kw):
        self.llamadas.append(mensajes)
        return "Respuesta [1]"


def test_el_prompt_numera_las_fuentes_e_incluye_la_pregunta():
    m = construir_mensajes("¿Qué hay en Plaza Botero?", FUENTES)
    assert m[0]["role"] == "system" and "ÚNICAMENTE" in m[0]["content"]
    usuario = m[1]["content"]
    assert "[1] Guía de Medellín\nPlaza Botero tiene 23 esculturas." in usuario
    assert "[2] Sin título\nEl Museo de Antioquia" in usuario
    assert usuario.endswith("Pregunta: ¿Qué hay en Plaza Botero?")


def test_sin_fuentes_no_llama_al_llm():
    llm = LLMFalso()
    assert responder("¿algo?", [], llm) == SIN_CONTEXTO
    assert llm.llamadas == []


def test_con_fuentes_devuelve_lo_que_genera_el_llm():
    llm = LLMFalso()
    assert responder("¿Qué hay?", FUENTES, llm) == "Respuesta [1]"
    assert len(llm.llamadas) == 1


# --- ClienteGroq ----------------------------------------------------------
def groq_falso(contenido="  Hola  ", error=None):
    def crear(**kw):
        crear.kwargs = kw
        if error:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=contenido))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=crear))), crear


def test_groq_devuelve_el_texto_sin_espacios_y_usa_el_modelo_configurado(monkeypatch):
    monkeypatch.delenv("GROQ_REASONING_EFFORT", raising=False)
    cliente, crear = groq_falso()
    llm = ClienteGroq(modelo="openai/gpt-oss-20b", cliente=cliente)
    assert llm.generar([{"role": "user", "content": "x"}]) == "Hola"
    assert crear.kwargs["model"] == "openai/gpt-oss-20b"
    assert "reasoning_effort" not in crear.kwargs


def test_groq_pasa_reasoning_effort_si_esta_configurado(monkeypatch):
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "low")
    cliente, crear = groq_falso()
    ClienteGroq(cliente=cliente).generar([])
    assert crear.kwargs["reasoning_effort"] == "low"


def test_groq_sin_clave_da_un_error_claro(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMNoConfigurado, match="GROQ_API_KEY"):
        ClienteGroq(api_key=None).generar([])


def test_groq_respuesta_vacia_y_errores_de_red():
    with pytest.raises(LLMError, match="vacía"):
        ClienteGroq(cliente=groq_falso(contenido=None)[0]).generar([])
    with pytest.raises(LLMError, match="Falló la llamada"):
        ClienteGroq(cliente=groq_falso(error=TimeoutError("lento"))[0]).generar([])
