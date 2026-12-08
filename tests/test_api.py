"""Pruebas de la API que no necesitan MongoDB ni el LLM."""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from turismorag.api.main import app  # noqa: E402

cliente = TestClient(app)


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
