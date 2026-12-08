"""Pruebas de los embeddings de imágenes y de la carga del dataset (sin modelo ni MongoDB)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from bson import json_util

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tests"))

from turismorag.dataset.construir import oid_estable  # noqa: E402
from turismorag.imagenes import preparar_imagenes  # noqa: E402
from turismorag.ingesta import cargar_dataset  # noqa: E402
from turismorag.schemas import DIM_IMAGEN, SCHEMAS  # noqa: E402
from validador_local import errores  # noqa: E402


class ClipFalso:
    nombre_corto = "clip-ViT-B-32"

    def __init__(self, falla_en=None):
        self.falla_en = falla_en

    def codificar_imagenes(self, rutas):
        vs = []
        for r in rutas:
            if self.falla_en and Path(r).name == self.falla_en:
                raise OSError("imagen corrupta")
            v = np.random.default_rng(len(Path(r).name)).normal(size=DIM_IMAGEN)
            vs.append(v / np.linalg.norm(v))
        return np.array(vs)


def registro(nombre):
    return {
        "_id": oid_estable(f"img:{nombre}"), "ruta_archivo": f"data/imagenes/{nombre}",
        "url_origen": "https://commons.example/File:X", "url_descarga": "https://upload.example/x.jpg",
        "licencia": "CC BY-SA 4.0", "autor": "Ana", "descripcion": "Vista de la ciudad.",
        "etiquetas": ["colombia"], "id_ciudad": oid_estable("ciudad:medellin"),
        "id_lugar": None, "id_evento": None,
    }


def preparar_carpeta(tmp_path, nombres):
    (tmp_path / "data" / "imagenes").mkdir(parents=True)
    for n in nombres:
        (tmp_path / "data" / "imagenes" / n).write_bytes(b"x")


def test_los_registros_completos_cumplen_el_esquema(tmp_path):
    preparar_carpeta(tmp_path, ["a.jpg", "bb.jpg"])
    regs, faltantes = preparar_imagenes([registro("a.jpg"), registro("bb.jpg")], tmp_path, ClipFalso())
    assert faltantes == [] and len(regs) == 2
    for r in regs:
        assert not errores(r, SCHEMAS["imagenes"])
        assert len(r["embedding"]) == DIM_IMAGEN and r["modelo"] == "clip-ViT-B-32"
        assert "url_descarga" not in r
        assert abs(sum(x * x for x in r["embedding"]) - 1) < 1e-6


def test_imagen_ausente_se_omite_y_se_reporta(tmp_path):
    preparar_carpeta(tmp_path, ["a.jpg"])
    regs, faltantes = preparar_imagenes([registro("a.jpg"), registro("no_esta.jpg")], tmp_path, ClipFalso())
    assert [r["ruta_archivo"] for r in regs] == ["data/imagenes/a.jpg"]
    assert len(faltantes) == 1 and "no_esta.jpg" in faltantes[0]


def test_imagen_corrupta_no_tumba_a_las_demas(tmp_path):
    preparar_carpeta(tmp_path, ["a.jpg", "mala.jpg", "bb.jpg"])
    meta = [registro(n) for n in ("a.jpg", "mala.jpg", "bb.jpg")]
    regs, faltantes = preparar_imagenes(meta, tmp_path, ClipFalso(falla_en="mala.jpg"))
    assert [r["ruta_archivo"].split("/")[-1] for r in regs] == ["a.jpg", "bb.jpg"]
    assert len(faltantes) == 1 and "mala.jpg" in faltantes[0]


def test_sin_imagenes_devuelve_listas_vacias(tmp_path):
    assert preparar_imagenes([], tmp_path, ClipFalso()) == ([], [])


class ColeccionFalsa:
    def __init__(self):
        self.operaciones = []

    def bulk_write(self, ops, ordered=False):
        self.operaciones.extend(ops)

        class R:
            upserted_count, matched_count = len(ops), 0

        return R()


class BDFalsa(dict):
    def __missing__(self, k):
        self[k] = ColeccionFalsa()
        return self[k]


def test_cargar_dataset_respeta_el_orden_y_omite_lo_que_falta(tmp_path):
    for n in ("ciudades", "lugares", "documentos"):
        (tmp_path / f"{n}.json").write_text(
            json_util.dumps([{"_id": oid_estable(n), "nombre": n}]), encoding="utf-8")
    db = BDFalsa()
    resultados, ausentes = cargar_dataset(db, tmp_path)
    assert [r.coleccion for r in resultados] == ["ciudades", "lugares", "documentos"]
    assert all(r.guardados == 1 for r in resultados)
    assert len(ausentes) == 1 and "embeber_imagenes" in ausentes[0]


def test_una_dependencia_faltante_falla_una_vez_y_claro(tmp_path):
    import pytest

    class SinPillow(ClipFalso):
        def codificar_imagenes(self, rutas):
            raise ModuleNotFoundError("No module named 'PIL'")

    preparar_carpeta(tmp_path, ["a.jpg", "bb.jpg"])
    with pytest.raises(ImportError, match="PIL"):
        preparar_imagenes([registro("a.jpg"), registro("bb.jpg")], tmp_path, SinPillow())


def test_cargar_dataset_carga_los_sinteticos_si_existen(tmp_path):
    for n in ("ciudades", "lugares", "lugares_sinteticos", "eventos_sinteticos", "documentos"):
        (tmp_path / f"{n}.json").write_text(
            json_util.dumps([{"_id": oid_estable(n), "nombre": n}]), encoding="utf-8")
    resultados, ausentes = cargar_dataset(BDFalsa(), tmp_path)
    assert [r.coleccion for r in resultados] == ["ciudades", "lugares", "lugares", "eventos", "documentos"]
    assert len(ausentes) == 1  # solo falta imagenes.json
