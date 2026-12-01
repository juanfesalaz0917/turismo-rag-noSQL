"""Pruebas de la lectura de credenciales (no necesitan MongoDB)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag import config  # noqa: E402

VARIABLES = ["MONGO_MODO", "MONGO_USER", "MONGO_PASSWORD", "MONGO_CLUSTER", "MONGO_URI"]


@pytest.fixture
def entorno(monkeypatch):
    for k in VARIABLES:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_quita_espacios_sobrantes(entorno):
    entorno.setenv("MONGO_USER", "  usuario  ")
    assert config.obtener("MONGO_USER") == "usuario"


def test_valor_solo_con_espacios_usa_el_por_defecto(entorno):
    entorno.setenv("MONGO_URI", "   ")
    assert config.obtener("MONGO_URI", "por_defecto") == "por_defecto"


def test_atlas_codifica_la_clave(entorno):
    entorno.setenv("MONGO_MODO", "atlas")
    entorno.setenv("MONGO_USER", "u")
    entorno.setenv("MONGO_PASSWORD", "p@ss:w/rd")
    entorno.setenv("MONGO_CLUSTER", "turismorag.abc.mongodb.net")
    uri = config.uri_mongo()
    assert uri.startswith("mongodb+srv://u:p%40ss%3Aw%2Frd@turismorag.abc.mongodb.net/")


@pytest.mark.parametrize("cluster", [
    "mongodb+srv://u:p@turismorag.abc.mongodb.net/",
    "<usuario>:<clave>@turismorag.abc.mongodb.net",
    "turismorag.abc.mongodb.net/",
])
def test_cluster_con_formato_incorrecto_se_rechaza(entorno, cluster):
    entorno.setenv("MONGO_MODO", "atlas")
    entorno.setenv("MONGO_USER", "u")
    entorno.setenv("MONGO_PASSWORD", "p")
    entorno.setenv("MONGO_CLUSTER", cluster)
    with pytest.raises(RuntimeError, match="MONGO_CLUSTER debe contener solo el host"):
        config.uri_mongo()


def test_modo_invalido(entorno):
    entorno.setenv("MONGO_MODO", "nube")
    with pytest.raises(ValueError):
        config.modo()
