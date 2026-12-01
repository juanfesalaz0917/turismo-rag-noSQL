"""Pruebas locales de esquemas, ejemplos e índices (no necesitan MongoDB).

Ejecutar:  python -m pytest tests -q        (o)   python tests/test_esquemas.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tests"))

from turismorag.casos_prueba import cargar_ejemplos, construir_casos  # noqa: E402
from turismorag.indexes import INDICES, INDICES_VECTORIALES  # noqa: E402
from turismorag.schemas import SCHEMAS  # noqa: E402
from validador_local import errores  # noqa: E402


def test_hay_un_ejemplo_por_coleccion():
    ej = cargar_ejemplos()
    assert set(ej) == set(SCHEMAS), f"faltan/sobran ejemplos: {set(ej) ^ set(SCHEMAS)}"


def test_todos_los_ejemplos_cumplen_su_esquema():
    for coleccion, docs in cargar_ejemplos().items():
        for doc in docs:
            e = errores(doc, SCHEMAS[coleccion])
            assert not e, f"{coleccion} {doc.get('_id')}: {e}"


def test_casos_de_prueba_dan_el_resultado_esperado():
    malos = []
    for caso in construir_casos():
        pasa = not errores(caso.documento, SCHEMAS[caso.coleccion])
        if pasa != caso.debe_pasar:
            malos.append(caso.id)
    assert not malos, f"casos con resultado inesperado: {malos}"


def test_indices_solo_sobre_colecciones_existentes():
    assert set(INDICES) <= set(SCHEMAS)
    assert set(INDICES_VECTORIALES) <= set(SCHEMAS)


def test_indices_obligatorios_del_enunciado():
    docs = {tuple(k) for k, _ in INDICES["documentos"]}
    assert (("fecha", 1), ("idioma", 1)) in docs
    textos = [k for k, _ in INDICES["documentos"] if any(v == "text" for _, v in k)]
    assert textos and ("contenido_texto", "text") in textos[0]


def test_maximo_un_indice_de_texto_por_coleccion():
    for coleccion, specs in INDICES.items():
        n = sum(1 for k, _ in specs if any(v == "text" for _, v in k))
        assert n <= 1, coleccion


def test_limite_de_indices_de_busqueda_en_m0():
    assert len(INDICES_VECTORIALES) <= 3


def test_campos_de_filtro_vectorial_son_obligatorios():
    for coleccion, (_, definicion) in INDICES_VECTORIALES.items():
        esquema = SCHEMAS[coleccion]
        for campo in definicion["fields"]:
            if campo["type"] == "vector":
                assert campo["path"] in esquema["required"]
                dim = esquema["properties"][campo["path"]]["maxItems"]
                assert dim == campo["numDimensions"], coleccion
        if coleccion == "chunks":
            for campo in definicion["fields"]:
                assert campo["path"] in esquema["required"], f"chunks.{campo['path']} debe ser obligatorio"


def test_nombres_de_indices_unicos_por_coleccion():
    for coleccion, specs in INDICES.items():
        nombres = [o["name"] for _, o in specs]
        assert len(nombres) == len(set(nombres)), coleccion


def test_colecciones_antiguas_no_son_las_nuevas():
    from turismorag.schemas import COLECCIONES_ANTIGUAS
    assert len(COLECCIONES_ANTIGUAS) == 12
    assert not set(COLECCIONES_ANTIGUAS) & set(SCHEMAS)


def test_consultas_de_chunking():
    import json
    datos = json.loads((RAIZ / "consultas" / "consultas_chunking.json").read_text(encoding="utf-8"))
    consultas = datos["consultas"]
    assert len(consultas) == 10
    for q in consultas:
        assert q["respuesta_esperada"].strip(), q["id"]
        assert q["idioma"] in ("es", "en")


if __name__ == "__main__":
    fallos = 0
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            try:
                fn()
                print(f"✅ {nombre}")
            except AssertionError as e:
                fallos += 1
                print(f"❌ {nombre}: {e}")
    sys.exit(1 if fallos else 0)
