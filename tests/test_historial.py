"""Historial de consultas con una base de datos falsa (sin MongoDB)."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bson import ObjectId  # noqa: E402

from turismorag import historial  # noqa: E402


class Coleccion:
    def __init__(self, documentos=None):
        self.documentos = documentos or []
        self.actualizaciones = []

    def insert_one(self, doc):
        doc = {"_id": ObjectId(), **doc}
        self.documentos.append(doc)

        class R:
            inserted_id = doc["_id"]

        return R()

    def find_one(self, filtro, proyeccion=None):
        return next((d for d in self.documentos if d["_id"] == filtro["_id"]), None)

    def update_one(self, filtro, cambio):
        self.actualizaciones.append((filtro, cambio))


class BD:
    def __init__(self, usuarios=None):
        self.usuarios = Coleccion(usuarios)
        self.consultas = Coleccion()


def test_crear_usuario_empieza_sin_historial():
    db = BD()
    nuevo = historial.crear_usuario(db, "Ana", "ana@ejemplo.org", "turista")
    assert db.usuarios.documentos[0]["_id"] == nuevo
    assert db.usuarios.documentos[0]["consultas_recientes"] == []


def test_registrar_guarda_la_consulta_y_la_empuja_con_tope_de_20():
    db = BD()
    usuario, chunk = ObjectId(), ObjectId()
    ahora = datetime(2026, 12, 8, tzinfo=timezone.utc)
    id_c = historial.registrar_consulta(
        db, id_usuario=str(usuario), texto="¿Qué ver?", endpoint="/rag", estrategia="sentence-aware",
        filtros={"idioma": "es"}, chunk_ids=[str(chunk)], respuesta="Plaza Botero", latencia_ms=12, ahora=ahora)
    doc = db.consultas.documentos[0]
    assert doc["_id"] == id_c and doc["id_usuario"] == usuario
    assert doc["chunks_recuperados"] == [chunk] and doc["latencia_ms"] == 12.0 and doc["fecha"] == ahora
    filtro, cambio = db.usuarios.actualizaciones[0]
    push = cambio["$push"]["consultas_recientes"]
    assert filtro == {"_id": usuario} and push["$slice"] == -20
    assert push["$each"][0]["id_consulta"] == id_c


def test_consultas_recientes_devuelve_la_mas_nueva_primero():
    u = ObjectId()
    a, b = ObjectId(), ObjectId()
    f = datetime(2026, 1, 1, tzinfo=timezone.utc)
    db = BD([{"_id": u, "consultas_recientes": [
        {"id_consulta": a, "texto_pregunta": "vieja", "fecha": f},
        {"id_consulta": b, "texto_pregunta": "nueva", "fecha": f}]}])
    r = historial.consultas_recientes(db, str(u))
    assert [c["texto_pregunta"] for c in r] == ["nueva", "vieja"]
    assert historial.consultas_recientes(db, str(ObjectId())) is None
