"""Pruebas de la construcción del dataset con respuestas simuladas de Wikimedia (sin internet)."""
from __future__ import annotations

import io
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest
from bson import json_util

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tests"))

from turismorag.dataset import catalogo  # noqa: E402
from turismorag.dataset.catalogo import Ciudad, Entrada  # noqa: E402
from turismorag.dataset.construir import (  # noqa: E402
    construir, escribir, nombre_candidato, oid_estable, readme, resumen, validar,
)
from turismorag.dataset.mediawiki import ClienteMediaWiki, ErrorWikimedia  # noqa: E402
from turismorag.dataset.texto import (  # noqa: E402
    partir_secciones, primer_parrafo, quitar_html, recortar, seleccionar_texto,
)
from turismorag.schemas import SCHEMAS  # noqa: E402
from validador_local import errores  # noqa: E402

AHORA = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
RELLENO = "Esta es una frase de relleno para que el artículo tenga suficiente texto. " * 4


def extracto(*secciones):
    partes = [f"Introducción del artículo. {RELLENO}"]
    for titulo, cuerpo in secciones:
        partes.append(f"== {titulo} ==\n{cuerpo} {RELLENO}")
    return "\n\n".join(partes)


def pagina(titulo, texto=None, imagen=None, otras=(), coords=(6.25, -75.56), desambiguacion=False):
    p = {
        "title": titulo, "extract": texto or extracto(("Historia", "Fue fundada hace siglos."),
                                                      ("Referencias", "[1] Una cita.")),
        "fullurl": f"https://es.wikipedia.org/wiki/{titulo.replace(' ', '_')}",
        "revisions": [{"timestamp": "2026-03-15T10:00:00Z"}],
        "pageprops": {"disambiguation": ""} if desambiguacion else {},
        "images": [{"ns": 6, "title": f"Archivo:{n.replace(' ', '_')}"} for n in otras],
    }
    if coords:
        p["coordinates"] = [{"lat": coords[0], "lon": coords[1]}]
    if imagen:
        p["pageimage"] = imagen.replace(" ", "_")
    return p


def info(ancho=1200, mime="image/jpeg", licencia="CC BY-SA 4.0"):
    meta = {"Artist": {"value": '<a href="x">Ana Pérez</a>'},
            "ImageDescription": {"value": "<p>Vista del <b>centro</b></p>"}}
    if licencia:
        meta["LicenseShortName"] = {"value": licencia}
    return {"thumburl": "https://upload.example/640.jpg", "thumbwidth": 640, "thumbheight": 480,
            "width": ancho, "height": 800, "mime": mime, "extmetadata": meta,
            "descriptionurl": "https://commons.example/File:X"}


class ClienteFalso:
    """Imita ClienteMediaWiki: paginas = {(proyecto, idioma, titulo): pagina}."""

    def __init__(self, paginas, commons):
        self.paginas, self.commons, self.descargas, self.consultas = paginas, commons, [], []

    def consultar(self, api, params):
        self.consultas.append((api, params["titles"]))
        if "commons" in api:
            paginas = []
            for t in params["titles"].split("|"):
                n = t.split(":", 1)[1]
                if n in self.commons:
                    paginas.append({"title": t, "imageinfo": [self.commons[n]]})
                else:
                    paginas.append({"title": t, "missing": True})
            return {"query": {"pages": paginas}}
        host = api.split("//")[1].split(".")
        clave = (host[1], host[0], params["titles"])
        if clave not in self.paginas:
            return {"query": {"pages": [{"title": params["titles"], "missing": True}]}}
        return {"query": {"pages": [self.paginas[clave]]}}

    def descargar(self, url, destino):
        self.descargas.append(url)
        Path(destino).parent.mkdir(parents=True, exist_ok=True)
        Path(destino).write_bytes(b"jpg" * 500)
        return True


CIUDADES = [
    Ciudad("medellin", "Medellín", "Antioquia", "Colombia", "Medellín", "Medellín", "Medellín"),
    Ciudad("paris", "París", "Isla de Francia", "Francia", "París", "Paris"),
]
ENTRADAS = [
    Entrada("plaza_botero", "Plaza Botero", "Plaza Botero", "medellin", "plaza"),
    Entrada("feria_flores", "Feria de las Flores", None, "medellin", None, "evento",
            es_alt=("Feria de las Flores (Medellín)",)),
    Entrada("monte_fuji", "Monte Fuji", "Mount Fuji", None, "reserva_natural", region="Japón",
            pais="Japón"),
    Entrada("no_existe", "Título inexistente", "Missing"),
]


@pytest.fixture
def cliente():
    paginas = {
        ("wikipedia", "es", "Medellín"): pagina("Medellín", imagen="Medellin skyline.jpg"),
        ("wikipedia", "en", "Medellín"): pagina("Medellín (en)", coords=None),
        ("wikivoyage", "es", "Medellín"): pagina("Medellín guía", coords=None),
        ("wikipedia", "es", "París"): pagina("París", imagen="Flag of Paris.jpg",
                                             otras=["Paris vista.jpg"], coords=(48.85, 2.35)),
        ("wikipedia", "es", "Plaza Botero"): pagina("Plaza Botero", imagen="Plaza Botero.jpg"),
        ("wikipedia", "en", "Plaza Botero"): pagina("Botero Plaza"),
        # la página principal es de desambiguación; el título alternativo sí existe
        ("wikipedia", "es", "Feria de las Flores"): pagina("Feria de las Flores", desambiguacion=True),
        ("wikipedia", "es", "Feria de las Flores (Medellín)"): pagina("Feria de las Flores (Medellín)",
                                                                       imagen="Silleteros.jpg"),
        ("wikipedia", "es", "Monte Fuji"): pagina("Monte Fuji", coords=(35.36, 138.73)),
    }
    commons = {
        "Medellin skyline.jpg": info(), "Plaza Botero.jpg": info(licencia="CC0"),
        "Paris vista.jpg": info(), "Silleteros.jpg": info(ancho=300),
    }
    return ClienteFalso(paginas, commons)


def armar(cliente, tmp_path, **kw):
    return construir(cliente, CIUDADES, ENTRADAS, dir_imagenes=tmp_path / "imagenes", ahora=AHORA,
                     log=lambda *_: None, **kw)


# --- catálogo -------------------------------------------------------------
def test_el_catalogo_es_consistente_y_mayoritariamente_colombiano():
    assert catalogo.validar_catalogo() == []
    co = sum(1 for e in catalogo.ENTRADAS if (catalogo.CIUDADES_POR_CLAVE.get(e.ciudad or "", None)
             and catalogo.CIUDADES_POR_CLAVE[e.ciudad].pais == "Colombia") or e.pais == "Colombia")
    assert co / len(catalogo.ENTRADAS) > 0.6
    assert any(c.pais != "Colombia" for c in catalogo.CIUDADES)
    assert len(catalogo.ENTRADAS) + len(catalogo.CIUDADES) >= 100


def test_el_catalogo_cubre_las_10_consultas_del_experimento():
    claves = {e.clave for e in catalogo.ENTRADAS} | {c.clave for c in catalogo.CIUDADES}
    for k in ("cartagena", "murallas_cartagena", "feria_flores", "paisaje_cafetero",
              "valle_cocora", "metrocable", "carnaval_barranquilla", "museo_del_oro",
              "gastronomia_cartagena", "eje_cafetero"):
        assert k in claves, k
    assert catalogo.ENTRADAS_POR_CLAVE["museo_del_oro"].en  # la consulta Q08 es en inglés


# --- texto ----------------------------------------------------------------
def test_secciones_excluidas_no_entran_ni_sus_subsecciones():
    t = "Intro.\n\n== Historia ==\nH.\n\n== Referencias ==\n[1] x\n=== Notas ===\nn\n\n== Turismo ==\nT."
    assert [s.titulo for s in partir_secciones(t)] == [None, "Historia", "Turismo"]


def test_seleccion_prioriza_turismo_cuando_no_cabe_todo():
    t = ("Intro del lugar.\n\n== Demografía ==\n" + "d " * 300 + "\n\n== Turismo ==\nHay playas bonitas.")
    texto, secciones, recortado = seleccionar_texto(t, 200)
    assert "playas" in texto and "Turismo" in secciones and recortado
    assert len(texto) <= 200


def test_texto_corto_se_conserva_completo_y_en_orden():
    t = "Intro.\n\n== Historia ==\nUno.\n\n== Turismo ==\nDos."
    texto, secciones, recortado = seleccionar_texto(t, 5000)
    assert texto == "Intro.\n\nUno.\n\nDos." and secciones == ["Historia", "Turismo"] and not recortado


def test_recortar_no_parte_parrafos():
    t, r = recortar("Uno.\n\nDos dos.\n\nTres tres tres.", 14)
    assert t == "Uno.\n\nDos dos." and r


def test_primer_parrafo_corta_en_oracion():
    p = primer_parrafo("Primera oración. Segunda oración larga que no cabe.\n\nOtro.", 30)
    assert p == "Primera oración."


def test_quitar_html():
    assert quitar_html('<a href="x">Ana</a> &amp; <b>Luis</b>') == "Ana & Luis"


# --- imágenes -------------------------------------------------------------
@pytest.mark.parametrize("nombre,ok", [
    ("Plaza Botero.jpg", True), ("Vista general.JPEG", True), ("Flag of Paris.jpg", False),
    ("Mapa de Medellín.jpg", False), ("Escudo.jpg", False), ("Logo.jpg", False),
    ("Diagrama.png", False), ("Icono.svg", False), ("Map of Cali.jpg", False),
    ("Mapfre building.jpg", True),
])
def test_filtro_de_nombres_de_imagen(nombre, ok):
    assert nombre_candidato(nombre) is ok


# --- construcción ---------------------------------------------------------
def test_el_dataset_cumple_el_esquema_y_se_enlaza(cliente, tmp_path):
    ds = armar(cliente, tmp_path)
    assert validar(ds, SCHEMAS, errores) == []
    ids_ciudad = {c["_id"] for c in ds.ciudades}
    assert all(d["id_ciudad"] is None or d["id_ciudad"] in ids_ciudad for d in ds.documentos)
    assert all(l["id_ciudad"] in ids_ciudad for l in ds.lugares)
    assert all(i["id_ciudad"] in ids_ciudad for i in ds.imagenes)


def test_documentos_por_idioma_y_tipo(cliente, tmp_path):
    ds = armar(cliente, tmp_path)
    claves = {(d["idioma"], d["tipo"]) for d in ds.documentos}
    assert claves == {("es", "articulo"), ("en", "articulo"), ("es", "guia")}
    guia = next(d for d in ds.documentos if d["tipo"] == "guia")
    assert guia["fuente"]["nombre"] == "Wikivoyage (es)" and "guía de viaje" in guia["titulo"]
    art = next(d for d in ds.documentos if d["titulo"] == "Plaza Botero")
    assert art["fuente"]["licencia"] == "CC BY-SA 4.0" and art["fecha"].year == 2026
    assert "Referencias" not in art["metadatos"]["secciones"] and "[1] Una cita" not in art["contenido_texto"]


def test_titulo_alternativo_y_desambiguacion(cliente, tmp_path):
    ds = armar(cliente, tmp_path)
    assert any(d["titulo"] == "Feria de las Flores (Medellín)" for d in ds.documentos)
    assert not any(d["titulo"] == "Feria de las Flores" for d in ds.documentos)


def test_lo_que_no_existe_se_reporta_y_no_rompe(cliente, tmp_path):
    ds = armar(cliente, tmp_path)
    assert any("Título inexistente" in f for f in ds.faltantes)
    assert any("wikipedia/en: Mount Fuji" in f for f in ds.faltantes)


def test_documentos_sin_ciudad_llevan_region(cliente, tmp_path):
    ds = armar(cliente, tmp_path)
    fuji = next(d for d in ds.documentos if d["titulo"] == "Monte Fuji")
    assert fuji["id_ciudad"] is None and fuji["region"] == "Japón"
    assert fuji["metadatos"]["pais"] == "Japón"
    assert not any(l["nombre"] == "Monte Fuji" for l in ds.lugares)  # sin ciudad no entra a lugares


def test_lugares_se_crean_con_tipo_ubicacion_e_imagen(cliente, tmp_path):
    ds = armar(cliente, tmp_path)
    plaza = next(l for l in ds.lugares if l["nombre"] == "Plaza Botero")
    assert plaza["tipo"] == "plaza" and plaza["ubicacion"]["coordinates"] == [-75.56, 6.25]
    assert len(plaza["imagenes"]) == 1


def test_imagenes_solo_validas_y_con_atribucion(cliente, tmp_path):
    ds = armar(cliente, tmp_path)
    nombres = {i["archivo_original"] for i in ds.imagenes}
    # París: la portada es una bandera (se descarta) y se usa otra foto de la página
    assert nombres == {"Medellin skyline.jpg", "Paris vista.jpg", "Plaza Botero.jpg"}
    # Silleteros.jpg mide 300 px de ancho: se descarta
    img = next(i for i in ds.imagenes if i["archivo_original"] == "Medellin skyline.jpg")
    assert img["autor"] == "Ana Pérez" and img["licencia"] == "CC BY-SA 4.0"
    assert img["descripcion"].startswith("Medellín.") and "Vista del centro" in img["descripcion"]
    assert img["ruta_archivo"] == "data/imagenes/ciudad_medellin.jpg"
    assert (tmp_path / "imagenes" / "ciudad_medellin.jpg").exists()
    assert "embedding" not in img


def test_max_imagenes_y_sin_directorio(cliente, tmp_path):
    assert len(armar(cliente, tmp_path, max_imagenes=1).imagenes) == 1
    cliente.descargas.clear()
    ds = construir(cliente, CIUDADES, ENTRADAS, dir_imagenes=None, ahora=AHORA, log=lambda *_: None)
    assert ds.imagenes == [] and cliente.descargas == []


def test_los_ids_son_estables_entre_ejecuciones(cliente, tmp_path):
    a = armar(cliente, tmp_path / "a")
    b = armar(cliente, tmp_path / "b")
    for col in ("ciudades", "lugares", "documentos", "imagenes"):
        assert [x["_id"] for x in getattr(a, col)] == [x["_id"] for x in getattr(b, col)]
    assert oid_estable("ciudad:medellin") == a.ciudades[0]["_id"]


def test_ciudad_sin_articulo_queda_con_su_nombre(tmp_path):
    ds = construir(ClienteFalso({}, {}), CIUDADES[:1], [], dir_imagenes=None, ahora=AHORA,
                   log=lambda *_: None)
    assert ds.ciudades[0]["descripcion"] == "Medellín, Antioquia, Colombia." and ds.advertencias
    assert validar(ds, SCHEMAS, errores) == []


def test_escribir_y_releer_conserva_tipos(cliente, tmp_path):
    ds = armar(cliente, tmp_path)
    escribir(ds, tmp_path / "data")
    docs = json_util.loads((tmp_path / "data" / "documentos.json").read_text(encoding="utf-8"))
    assert len(docs) == len(ds.documentos)
    assert docs[0]["_id"] == ds.documentos[0]["_id"] and docs[0]["fecha"].replace(tzinfo=None) == ds.documentos[0]["fecha"].replace(tzinfo=None)
    ciudades = json_util.loads((tmp_path / "data" / "ciudades.json").read_text(encoding="utf-8"))
    assert all(isinstance(x, float) for x in ciudades[0]["ubicacion"]["coordinates"])
    assert "Documentos" in resumen(ds) and "no se encontraron" in readme(ds, AHORA)


# --- cliente HTTP ---------------------------------------------------------
class RespuestaFalsa(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def test_cliente_reintenta_ante_429_y_usa_cache(tmp_path):
    llamadas = []

    def abrir(req, timeout):
        llamadas.append(req.full_url)
        if len(llamadas) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"Retry-After": "0"}, None)
        return RespuestaFalsa(b'{"query": {"pages": []}}')

    c = ClienteMediaWiki(cache_dir=tmp_path, pausa=0, abrir=abrir)
    import turismorag.dataset.mediawiki as mw
    mw.time.sleep = lambda s: None
    assert c.consultar("https://es.wikipedia.org/w/api.php", {"titles": "X"}) == {"query": {"pages": []}}
    assert len(llamadas) == 2
    c.consultar("https://es.wikipedia.org/w/api.php", {"titles": "X"})
    assert len(llamadas) == 2  # la segunda salió de la caché


def test_cliente_no_reintenta_un_403_y_falla_con_error_claro(tmp_path):
    def abrir(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    c = ClienteMediaWiki(pausa=0, abrir=abrir)
    with pytest.raises(ErrorWikimedia):
        c.consultar("https://es.wikipedia.org/w/api.php", {"titles": "X"})
    assert c.descargar("https://upload.wikimedia.org/x.jpg", tmp_path / "x.jpg") is False
