"""Los datos sintéticos deben cumplir los validadores y ejercitar la colección polimórfica."""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tests"))

from bson import ObjectId  # noqa: E402

from turismorag.dataset import sinteticos  # noqa: E402
from turismorag.schemas import SCHEMAS  # noqa: E402
from validador_local import errores  # noqa: E402

CIUDADES = [{"_id": ObjectId(), "nombre": n} for n in sinteticos.CENTROS]


def test_lugares_y_eventos_cumplen_los_validadores():
    lugares, eventos = sinteticos.construir(CIUDADES)
    for l in lugares:
        assert errores(l, SCHEMAS["lugares"]) == [], l["nombre"]
    for e in eventos:
        assert errores(e, SCHEMAS["eventos"]) == [], e["nombre"]


def test_hay_hoteles_y_restaurantes_con_campos_distintos():
    lugares, _ = sinteticos.construir(CIUDADES)
    hoteles = [l for l in lugares if l["tipo"] == "hotel"]
    restaurantes = [l for l in lugares if l["tipo"] == "restaurante"]
    assert hoteles and restaurantes
    assert all("estrellas" in h and "tipo_comida" not in h for h in hoteles)
    assert all("tipo_comida" in r and "estrellas" not in r for r in restaurantes)
    assert {h["estrellas"] for h in hoteles} >= {2, 3, 4, 5}


def test_los_ids_son_estables_y_unicos():
    a, b = sinteticos.construir(CIUDADES), sinteticos.construir(CIUDADES)
    assert [x["_id"] for x in a[0]] == [x["_id"] for x in b[0]]
    ids = [x["_id"] for x in a[0]] + [x["_id"] for x in a[1]]
    assert len(ids) == len(set(ids))


def test_todo_esta_marcado_como_sintetico():
    lugares, eventos = sinteticos.construir(CIUDADES)
    assert all(x["origen"] == "sintetico" for x in [*lugares, *eventos])
