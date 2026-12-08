"""Pruebas de la búsqueda de imágenes y sus endpoints (sin MongoDB ni CLIP)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from bson import ObjectId
from pymongo.errors import OperationFailure

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from turismorag.api.dependencias import Servicios, obtener_servicios  # noqa: E402
from turismorag.api.main import app  # noqa: E402
from turismorag.busqueda_imagenes import (  # noqa: E402
    BuscadorImagenes, ImagenInvalida, ImagenNoEncontrada,
)
from turismorag.retrieval import RecuperacionError  # noqa: E402

CIUDAD = ObjectId(f"{7:024x}")


def doc(n, puntaje=0.9):
    return {
        "_id": ObjectId(f"{n:024x}"), "ruta_archivo": f"data/imagenes/foto_{n}.jpg",
        "descripcion": f"Foto {n}", "licencia": "CC BY-SA 4.0", "autor": "Ana",
        "etiquetas": ["colombia"], "id_ciudad": CIUDAD, "puntaje": puntaje,
    }


class Coleccion:
    def __init__(self, respuestas=(), uno=None, error=None):
        self.respuestas, self.uno, self.error, self.pipelines = list(respuestas), uno, error, []

    def aggregate(self, pipeline):
        self.pipelines.append(pipeline)
        if self.error:
            raise self.error
        return self.respuestas

    def find_one(self, filtro, proyeccion=None):
        return self.uno

    def find(self, filtro, proyeccion=None):
        return [{"_id": CIUDAD, "nombre": "Medellín"}]


class BD:
    def __init__(self, imagenes):
        self.imagenes, self.ciudades = imagenes, Coleccion()


class ClipFalso:
    def codificar_textos(self, textos):
        return np.ones((len(textos), 512)) / np.sqrt(512)

    def codificar_imagenes(self, rutas):
        if getattr(rutas[0], "getvalue", lambda: b"")() == b"basura":
            raise OSError("cannot identify image file")
        return np.ones((len(rutas), 512)) / np.sqrt(512)


def buscador(*docs, **kw):
    return BuscadorImagenes(BD(Coleccion(docs, **kw)), ClipFalso())


def test_por_texto_usa_el_indice_de_imagenes_y_presenta_el_resultado():
    b = buscador(doc(1), doc(2, 0.8))
    r = b.por_texto("plaza con esculturas", k=2)
    busqueda = b.db.imagenes.pipelines[0][0]["$vectorSearch"]
    assert busqueda["index"] == "idx_vector_imagenes" and len(busqueda["queryVector"]) == 512
    assert "filter" not in busqueda and busqueda["limit"] == 2
    assert r[0]["url"] == "/imagenes/foto_1.jpg" and r[0]["ciudad"] == "Medellín"
    assert r[0]["id_ciudad"] == str(CIUDAD) and "embedding" not in r[0]


def test_filtra_por_ciudad_dentro_del_indice():
    b = buscador(doc(1))
    b.por_texto("x", id_ciudad=str(CIUDAD))
    assert b.db.imagenes.pipelines[0][0]["$vectorSearch"]["filter"] == {"id_ciudad": CIUDAD}


def test_por_imagen_id_excluye_la_propia_imagen():
    b = buscador(doc(1), doc(2), doc(3), uno={"_id": ObjectId(f"{1:024x}"), "embedding": [0.1] * 512})
    r = b.por_imagen_id(str(ObjectId(f"{1:024x}")), k=2)
    assert [x["imagen_id"] for x in r] == [str(ObjectId(f"{2:024x}")), str(ObjectId(f"{3:024x}"))]
    assert b.db.imagenes.pipelines[0][0]["$vectorSearch"]["limit"] == 3  # k + 1


def test_imagen_inexistente():
    with pytest.raises(ImagenNoEncontrada):
        buscador(uno=None).por_imagen_id("a" * 24)


def test_archivo_que_no_es_imagen():
    with pytest.raises(ImagenInvalida):
        buscador().por_archivo(b"basura")


def test_archivo_valido():
    assert buscador(doc(1)).por_archivo(b"contenido")[0]["descripcion"] == "Foto 1"


def test_indice_ausente_se_traduce_a_error_de_recuperacion():
    with pytest.raises(RecuperacionError):
        buscador(error=OperationFailure("index not found")).por_texto("x")


# --- endpoints ------------------------------------------------------------
class BuscadorFalso:
    def __init__(self, error=None):
        self.error, self.llamadas = error, []

    def _resp(self):
        if self.error:
            raise self.error
        return [{**{k: v for k, v in doc(1).items() if k not in ("_id", "id_ciudad")},
                 "imagen_id": "a" * 24, "url": "/imagenes/foto_1.jpg",
                 "id_ciudad": str(CIUDAD), "ciudad": "Medellín"}]

    def por_texto(self, consulta, k, id_ciudad):
        self.llamadas.append(("texto", consulta, k, id_ciudad))
        return self._resp()

    def por_imagen_id(self, imagen_id, k, id_ciudad):
        self.llamadas.append(("imagen", imagen_id, k, id_ciudad))
        return self._resp()


class RecuperadorFalso:
    def buscar(self, consulta, modo, estrategia, k, filtros):
        return [{"chunk_id": "c" * 24, "doc_id": "d" * 24, "titulo": "Guía", "chunk_texto": "Texto.",
                 "puntaje": 0.7, "estrategia_chunking": estrategia, "idioma": "es", "fecha": None}]


@pytest.fixture
def api():
    falso = BuscadorFalso()
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(RecuperadorFalso(), None, falso)
    yield TestClient(app), falso
    app.dependency_overrides.clear()


def test_endpoint_texto_a_imagen(api):
    cliente, falso = api
    r = cliente.post("/search/imagenes", json={"consulta": "catedral", "k": 3})
    assert r.status_code == 200
    j = r.json()
    assert j["tipo_consulta"] == "texto" and j["total"] == 1 and j["resultados"][0]["ciudad"] == "Medellín"
    assert falso.llamadas == [("texto", "catedral", 3, None)]


def test_endpoint_imagen_a_imagen(api):
    cliente, falso = api
    r = cliente.post("/search/imagenes", json={"imagen_id": "a" * 24})
    assert r.status_code == 200 and r.json()["tipo_consulta"] == "imagen"


@pytest.mark.parametrize("cuerpo", [{}, {"consulta": "x", "imagen_id": "a" * 24}, {"imagen_id": "xyz"}])
def test_endpoint_exige_exactamente_una_forma_de_consulta(api, cuerpo):
    assert api[0].post("/search/imagenes", json=cuerpo).status_code == 422


def test_endpoint_multimodal_devuelve_textos_e_imagenes(api):
    cliente, falso = api
    r = cliente.post("/search/multimodal", json={"consulta": "Plaza Botero", "k_imagenes": 2,
                                                  "filtros": {"id_ciudad": str(CIUDAD)}})
    assert r.status_code == 200
    j = r.json()
    assert len(j["textos"]) == 1 and len(j["imagenes"]) == 1
    assert falso.llamadas == [("texto", "Plaza Botero", 2, str(CIUDAD))]


@pytest.mark.parametrize("error,codigo", [
    (ImagenNoEncontrada("no existe"), 404), (RecuperacionError("sin índice"), 503),
])
def test_errores_se_traducen_a_http(error, codigo):
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(RecuperadorFalso(), None, BuscadorFalso(error))
    try:
        r = TestClient(app).post("/search/imagenes", json={"consulta": "x"})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == codigo


def test_sin_buscador_configurado_responde_503():
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(RecuperadorFalso(), None)
    try:
        assert TestClient(app).post("/search/imagenes", json={"consulta": "x"}).status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_openapi_documenta_las_rutas_de_imagenes():
    rutas = TestClient(app).get("/openapi.json").json()["paths"]
    assert "/search/imagenes" in rutas and "/search/multimodal" in rutas


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("python_multipart") is None, reason="falta python-multipart"
)
def test_endpoint_subir_imagen_busca_parecidas():
    class ConArchivo(BuscadorFalso):
        def por_archivo(self, contenido, k, id_ciudad):
            self.llamadas.append(("archivo", contenido, k, id_ciudad))
            return self._resp()

    falso = ConArchivo()
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(RecuperadorFalso(), None, falso)
    try:
        r = TestClient(app).post("/search/imagenes/subir?k=2", files={"archivo": ("a.jpg", b"datos", "image/jpeg")})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 200 and r.json()["tipo_consulta"] == "imagen"
    assert falso.llamadas == [("archivo", b"datos", 2, None)]
