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


# --- readiness y subida de imágenes ----------------------------------------
class _ColeccionFalsa:
    def estimated_document_count(self):
        return 7


class _BaseFalsa:
    chunks = _ColeccionFalsa()

    def __init__(self, error=None):
        self.error = error

    def command(self, _):
        if self.error:
            raise self.error
        return {"ok": 1}


def test_ready_con_mongodb_sano():
    rec = RecuperadorFalso()
    rec.db = _BaseFalsa()
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(rec, LLMFalso())
    r = cliente.get("/ready")
    assert r.status_code == 200 and r.json()["chunks"] == 7


def test_ready_devuelve_503_si_mongodb_no_responde():
    from pymongo.errors import ServerSelectionTimeoutError

    rec = RecuperadorFalso()
    rec.db = _BaseFalsa(ServerSelectionTimeoutError("caído"))
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(rec, LLMFalso())
    assert cliente.get("/ready").status_code == 503


@pytest.mark.skipif("/search/imagenes/subir" not in app.openapi()["paths"], reason="sin python-multipart")
def test_subida_rechaza_tipo_y_tamano():
    class Buscador:
        def por_archivo(self, *a):
            return []

    app.dependency_overrides[obtener_servicios] = lambda: Servicios(RecuperadorFalso(), LLMFalso(), Buscador())
    r = cliente.post("/search/imagenes/subir", files={"archivo": ("a.txt", b"hola", "text/plain")})
    assert r.status_code == 415
    grande = b"0" * (5 * 1024 * 1024 + 1)
    r = cliente.post("/search/imagenes/subir", files={"archivo": ("a.jpg", grande, "image/jpeg")})
    assert r.status_code == 413
    r = cliente.post("/search/imagenes/subir", files={"archivo": ("a.jpg", b"x", "image/jpeg")})
    assert r.status_code == 200


# --- usuarios, historial y analítica ----------------------------------------
class _Coleccion:
    def __init__(self, docs=None):
        self.docs, self.insertados = docs or [], []

    def find_one(self, filtro, proy=None):
        return next((d for d in self.docs if d["_id"] == filtro["_id"]), None)

    def insert_one(self, doc):
        from bson import ObjectId

        doc = {"_id": ObjectId(), **doc}
        self.insertados.append(doc)

        class R:
            inserted_id = doc["_id"]

        return R()

    def update_one(self, *a):
        self.insertados.append(a)


class _BD:
    def __init__(self, usuarios=None):
        self.usuarios, self.consultas = _Coleccion(usuarios), _Coleccion()


def _con_bd(db, resultados=None):
    rec = RecuperadorFalso(resultados or [])
    rec.db = db
    app.dependency_overrides[obtener_servicios] = lambda: Servicios(rec, LLMFalso())
    return rec


def test_search_con_usuario_inexistente_responde_404():
    _con_bd(_BD())
    r = cliente.post("/search", json={"consulta": "x", "id_usuario": "a" * 24})
    assert r.status_code == 404


def test_search_con_usuario_registra_la_consulta():
    from bson import ObjectId

    uid = ObjectId()
    db = _BD([{"_id": uid}])
    _con_bd(db, [RESULTADO])
    r = cliente.post("/search", json={"consulta": "esculturas", "id_usuario": str(uid),
                                      "filtros": {"fecha_desde": "2024-01-01"}})
    assert r.status_code == 200
    guardada = db.consultas.insertados[0]
    assert guardada["endpoint"] == "/search" and guardada["filtros"] == {"fecha_desde": "2024-01-01"}
    assert guardada["respuesta"] is None


def test_search_sin_usuario_no_toca_el_historial():
    db = _BD()
    _con_bd(db, [RESULTADO])
    assert cliente.post("/search", json={"consulta": "x"}).status_code == 200
    assert db.consultas.insertados == []


def test_rag_con_usuario_guarda_la_respuesta():
    from bson import ObjectId

    uid = ObjectId()
    db = _BD([{"_id": uid}])
    _con_bd(db, [RESULTADO])
    r = cliente.post("/rag", json={"pregunta": "¿Qué hay?", "id_usuario": str(uid)})
    assert r.status_code == 200
    assert db.consultas.insertados[0]["respuesta"] == "Tiene esculturas [1]"


def test_historial_de_usuario_inexistente_responde_404():
    _con_bd(_BD())
    assert cliente.get(f"/usuarios/{'b' * 24}/historial").status_code == 404


def test_crear_usuario_valida_el_email():
    _con_bd(_BD())
    assert cliente.post("/usuarios", json={"nombre": "Ana", "email": "no-es-correo"}).status_code == 422
    r = cliente.post("/usuarios", json={"nombre": "Ana", "email": "ana@ejemplo.org"})
    assert r.status_code == 201 and len(r.json()["id"]) == 24


def test_eventos_rechaza_rango_invertido_y_openapi_lista_la_analitica():
    _con_bd(_BD())
    assert cliente.get("/eventos?desde=2027-05-01&hasta=2027-01-01").status_code == 422
    rutas = cliente.get("/openapi.json").json()["paths"]
    for ruta in ("/eventos", "/analitica/precios", "/ciudades/{id_ciudad}/resumen", "/usuarios"):
        assert ruta in rutas
