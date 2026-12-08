"""Arma el dataset: descarga los artículos del catálogo y los convierte en
documentos de las colecciones `ciudades`, `lugares`, `documentos` e `imagenes`.

Fuentes (todas con licencia libre y atribución en cada documento):
  - Wikipedia (es/en): artículos -> documentos de tipo "articulo".
  - Wikivoyage (es/en): guías de viaje -> documentos de tipo "guia".
  - Wikimedia Commons: fotografías (solo JPEG con licencia libre) -> `imagenes`.

Los _id se derivan de una clave estable (SHA-1), así volver a generar el dataset
produce los mismos identificadores y la carga a MongoDB es idempotente.
"""
from __future__ import annotations

import copy
import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from bson import ObjectId, json_util

from .catalogo import CIUDADES, CIUDADES_POR_CLAVE, ENTRADAS, Ciudad, Entrada
from .mediawiki import API_COMMONS, ClienteMediaWiki, ErrorWikimedia, url_api
from .texto import limpiar_extracto, primer_parrafo, quitar_html, seleccionar_texto

LICENCIA_TEXTO = "CC BY-SA 4.0"
DIR_IMAGENES = "data/imagenes"
# Palabras que delatan imágenes que no son fotografías del lugar.
_EXCLUIR_NOMBRE = re.compile(
    r"(?<![a-z])(map|mapa|flag|bandera|escudo|coat|logo|seal|icon|locator|location|"
    r"diagram|plan|symbol|signature|firma|banner|ubicaci[oó]n)(?![a-z])",
    re.IGNORECASE,
)


def oid_estable(clave: str) -> ObjectId:
    return ObjectId(hashlib.sha1(f"turismorag:{clave}".encode("utf-8")).digest()[:12])


@dataclass
class Pagina:
    proyecto: str
    idioma: str
    titulo: str
    url: str
    extracto: str
    fecha: datetime
    coordenadas: tuple[float, float] | None = None  # (lat, lon)
    imagen_principal: str | None = None
    imagenes: list[str] = field(default_factory=list)


@dataclass
class Dataset:
    ciudades: list[dict] = field(default_factory=list)
    lugares: list[dict] = field(default_factory=list)
    documentos: list[dict] = field(default_factory=list)
    imagenes: list[dict] = field(default_factory=list)
    faltantes: list[str] = field(default_factory=list)
    advertencias: list[str] = field(default_factory=list)


# --- lectura de páginas ---------------------------------------------------
def _nombre_archivo(titulo: str) -> str:
    """'Archivo:Foo_bar.jpg' -> 'Foo bar.jpg' (sin espacio de nombres)."""
    return titulo.split(":", 1)[-1].replace("_", " ").strip()


def obtener_pagina(
    cliente: ClienteMediaWiki, proyecto: str, idioma: str, titulos: list[str], ahora: datetime
) -> Pagina | None:
    """Prueba cada título (el principal y los alternativos) hasta encontrar una
    página real. Descarta las inexistentes, las de desambiguación y las muy cortas."""
    props = "extracts|info|revisions|pageprops"
    if proyecto == "wikipedia":
        props += "|coordinates|pageimages|images"
    for titulo in [t for t in titulos if t]:
        try:
            datos = cliente.consultar(
                url_api(proyecto, idioma),
                {
                    "action": "query", "redirects": "1", "titles": titulo, "prop": props,
                    "explaintext": "1", "exsectionformat": "wiki", "inprop": "url",
                    "rvprop": "timestamp", "rvlimit": "1", "ppprop": "disambiguation",
                    "colimit": "1", "coprimary": "primary", "piprop": "name", "imlimit": "60",
                },
            )
        except ErrorWikimedia:
            continue
        paginas = datos.get("query", {}).get("pages", [])
        if not paginas:
            continue
        p = paginas[0]
        extracto = limpiar_extracto(p.get("extract") or "")
        if p.get("missing") or p.get("invalid") or "disambiguation" in (p.get("pageprops") or {}):
            continue
        if len(extracto) < 200:
            continue
        marca = (p.get("revisions") or [{}])[0].get("timestamp")
        fecha = datetime.fromisoformat(marca.replace("Z", "+00:00")) if marca else ahora
        coords = None
        if p.get("coordinates"):
            c = p["coordinates"][0]
            coords = (float(c["lat"]), float(c["lon"]))
        return Pagina(
            proyecto, idioma, p["title"], p.get("fullurl") or "", extracto, fecha, coords,
            p.get("pageimage"),
            [_nombre_archivo(i["title"]) for i in p.get("images", []) if i.get("ns") == 6],
        )
    return None


# --- imágenes -------------------------------------------------------------
def nombre_candidato(nombre: str) -> bool:
    n = nombre.lower().replace("_", " ")
    return n.endswith((".jpg", ".jpeg")) and not _EXCLUIR_NOMBRE.search(n.rsplit(".", 1)[0])


def info_imagenes(cliente: ClienteMediaWiki, nombres: list[str]) -> dict[str, dict]:
    """Metadatos de Commons (URL de miniatura, tamaño, licencia, autor) por nombre."""
    if not nombres:
        return {}
    datos = cliente.consultar(
        API_COMMONS,
        {
            "action": "query", "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": "640", "titles": "|".join("File:" + n for n in nombres),
            "iiextmetadatafilter": "ImageDescription|Artist|LicenseShortName|UsageTerms",
        },
    )
    salida = {}
    for p in datos.get("query", {}).get("pages", []):
        if p.get("missing") or not p.get("imageinfo"):
            continue
        salida[_nombre_archivo(p["title"])] = p["imageinfo"][0]
    return salida


def imagen_valida(info: dict) -> bool:
    meta = info.get("extmetadata") or {}
    licencia = (meta.get("LicenseShortName") or {}).get("value", "")
    return (
        info.get("mime") == "image/jpeg"
        and info.get("width", 0) >= 500
        and info.get("height", 0) >= 300
        and bool(info.get("thumburl"))
        and bool(licencia.strip())
    )


def elegir_imagenes(
    cliente: ClienteMediaWiki, pagina: Pagina, usadas: set[str], cuantas: int
) -> list[tuple[str, dict]]:
    """Las primeras `cuantas` fotos válidas de la página (la principal va primero)."""
    candidatos = []
    for n in ([pagina.imagen_principal.replace("_", " ")] if pagina.imagen_principal else []) + pagina.imagenes:
        if n not in candidatos and n not in usadas and nombre_candidato(n):
            candidatos.append(n)
    if not candidatos:
        return []
    try:
        infos = info_imagenes(cliente, candidatos[:6])
    except ErrorWikimedia:
        return []
    return [(n, infos[n]) for n in candidatos[:6] if n in infos and imagen_valida(infos[n])][:cuantas]


# --- construcción ---------------------------------------------------------
def _punto(coordenadas: tuple[float, float] | None) -> dict | None:
    if not coordenadas:
        return None
    lat, lon = coordenadas
    return {"type": "Point", "coordinates": [float(lon), float(lat)]}


def _documento(
    pagina: Pagina, clave: str, tipo: str, id_ciudad: ObjectId | None, region: str | None,
    pais: str | None, categoria: str, imagenes: list[ObjectId], max_caracteres: int,
    ahora: datetime,
) -> dict | None:
    texto, secciones, recortado = seleccionar_texto(pagina.extracto, max_caracteres)
    if len(texto) < 50:
        return None
    if tipo == "guia":
        titulo = (f"{pagina.titulo}: guía de viaje (Wikivoyage)" if pagina.idioma == "es"
                  else f"{pagina.titulo} travel guide (Wikivoyage)")
        metadatos = {"entidad": "Wikivoyage", "publico_objetivo": "viajero"}
    else:
        titulo = pagina.titulo
        metadatos = {"categoria": categoria}
    metadatos.update({
        "pais": pais, "secciones": secciones, "num_caracteres": len(texto),
        "texto_recortado": recortado, "titulo_pagina": pagina.titulo,
        "fecha_consulta": ahora.date().isoformat(),
    })
    nombre = "Wikivoyage" if pagina.proyecto == "wikivoyage" else "Wikipedia"
    doc = {
        "_id": oid_estable(f"doc:{clave}:{pagina.idioma}:{tipo}"),
        "titulo": titulo,
        "tipo": tipo,
        "idioma": pagina.idioma,
        "fecha": pagina.fecha,
        "fuente": {"nombre": f"{nombre} ({pagina.idioma})", "url": pagina.url, "licencia": LICENCIA_TEXTO},
        "contenido_texto": texto,
        "id_ciudad": id_ciudad,
        "metadatos": {k: v for k, v in metadatos.items() if v is not None},
        "imagenes": list(imagenes),
    }
    if region:
        doc["region"] = region
    return doc


def _registro_imagen(
    nombre: str, info: dict, clave: str, n: int, ciudad: Ciudad, id_lugar: ObjectId | None,
    titulo_pagina: str, etiquetas: list[str],
) -> dict:
    meta = info.get("extmetadata") or {}
    archivo = f"{clave}.jpg" if n == 1 else f"{clave}_{n}.jpg"
    descripcion = quitar_html((meta.get("ImageDescription") or {}).get("value"))
    descripcion = (f"{titulo_pagina}. {descripcion}" if descripcion else titulo_pagina)[:400]
    return {
        "_id": oid_estable(f"img:{archivo}"),
        "ruta_archivo": f"{DIR_IMAGENES}/{archivo}",
        "url_origen": info.get("descriptionurl") or "",
        "url_descarga": info["thumburl"],
        "licencia": meta["LicenseShortName"]["value"].strip(),
        "autor": quitar_html((meta.get("Artist") or {}).get("value")) or "Desconocido",
        "descripcion": descripcion,
        "etiquetas": etiquetas,
        "id_ciudad": oid_estable(f"ciudad:{ciudad.clave}"),
        "id_lugar": id_lugar,
        "id_evento": None,
        "archivo_original": nombre,
        "ancho": info.get("thumbwidth"),
        "alto": info.get("thumbheight"),
    }


def construir(
    cliente: ClienteMediaWiki,
    ciudades: list[Ciudad] | None = None,
    entradas: list[Entrada] | None = None,
    *,
    max_caracteres: int = 8000,
    max_imagenes: int = 120,
    imagenes_por_pagina: int = 1,
    dir_imagenes: Path | None = None,
    ahora: datetime | None = None,
    limite: int | None = None,
    log: Callable[[str], None] = print,
) -> Dataset:
    ciudades = list(ciudades if ciudades is not None else CIUDADES)
    entradas = list(entradas if entradas is not None else ENTRADAS)
    if limite:
        ciudades, entradas = ciudades[:limite], entradas[:limite]
    ahora = ahora or datetime.now(timezone.utc)
    ds = Dataset()
    vistos: set[tuple] = set()
    usadas: set[str] = set()

    def agregar_doc(doc: dict | None, pagina: Pagina | None):
        if doc is None or pagina is None:
            return
        llave = (pagina.proyecto, pagina.idioma, pagina.titulo)
        if llave in vistos:
            return
        vistos.add(llave)
        ds.documentos.append(doc)

    def imagenes_de(pagina: Pagina | None, clave: str, ciudad: Ciudad | None,
                    id_lugar: ObjectId | None, etiquetas: list[str]) -> list[ObjectId]:
        if not (pagina and ciudad and dir_imagenes) or len(ds.imagenes) >= max_imagenes:
            return []
        ids = []
        for n, (nombre, info) in enumerate(elegir_imagenes(cliente, pagina, usadas, imagenes_por_pagina), 1):
            reg = _registro_imagen(nombre, info, clave, n, ciudad, id_lugar, pagina.titulo, etiquetas)
            if not cliente.descargar(reg["url_descarga"], Path(dir_imagenes) / Path(reg["ruta_archivo"]).name):
                ds.advertencias.append(f"No se pudo descargar la imagen {nombre} ({clave})")
                continue
            usadas.add(nombre)
            ds.imagenes.append(reg)
            ids.append(reg["_id"])
        return ids

    def buscar(proyecto, idioma, principal, alternos, etiqueta):
        if not principal:
            return None
        pagina = obtener_pagina(cliente, proyecto, idioma, [principal, *alternos], ahora)
        if pagina is None:
            ds.faltantes.append(f"{proyecto}/{idioma}: {principal}  [{etiqueta}]")
        return pagina

    # --- ciudades
    for i, c in enumerate(ciudades, 1):
        log(f"[ciudad {i}/{len(ciudades)}] {c.nombre}")
        es = buscar("wikipedia", "es", c.es, c.es_alt, c.clave)
        en = buscar("wikipedia", "en", c.en, c.en_alt, c.clave)
        base = es or en
        id_c = oid_estable(f"ciudad:{c.clave}")
        reg = {
            "_id": id_c, "nombre": c.nombre, "departamento": c.departamento, "pais": c.pais,
            "descripcion": primer_parrafo(base.extracto, 600) if base
            else f"{c.nombre}, {c.departamento}, {c.pais}.",
            "fecha_actualizacion": ahora,
        }
        if base and base.coordenadas:
            reg["ubicacion"] = _punto(base.coordenadas)
        elif not base:
            ds.advertencias.append(f"Ciudad {c.nombre}: sin artículo, quedó solo con su nombre")
        ds.ciudades.append(reg)
        etiquetas = [c.nombre.lower(), c.pais.lower(), "ciudad"]
        ids_img = imagenes_de(es or en, f"ciudad_{c.clave}", c, None, etiquetas)
        for pg in (es, en):
            agregar_doc(pg and _documento(pg, f"ciudad:{c.clave}", "articulo", id_c, None, c.pais,
                                          "ciudad", ids_img, max_caracteres, ahora), pg)
        for proyecto_idioma, titulo_guia in (("es", c.guia_es), ("en", c.guia_en)):
            guia = buscar("wikivoyage", proyecto_idioma, titulo_guia, (), f"guía de {c.clave}")
            agregar_doc(guia and _documento(guia, f"guia:{c.clave}", "guia", id_c, None, c.pais,
                                            "guia", ids_img, max_caracteres, ahora), guia)

    # --- atracciones, eventos, regiones y gastronomía
    for i, e in enumerate(entradas, 1):
        log(f"[entrada {i}/{len(entradas)}] {e.es}")
        ciudad = CIUDADES_POR_CLAVE.get(e.ciudad) if e.ciudad else None
        es = buscar("wikipedia", "es", e.es, e.es_alt, e.clave)
        en = buscar("wikipedia", "en", e.en, e.en_alt, e.clave)
        base = es or en
        if base is None:
            continue
        id_ciudad = oid_estable(f"ciudad:{ciudad.clave}") if ciudad else None
        pais = ciudad.pais if ciudad else e.pais
        id_lugar = oid_estable(f"lugar:{e.clave}") if (e.tipo and ciudad) else None
        etiquetas = [t.lower() for t in (
            re.sub(r"\s*\(.*?\)\s*$", "", base.titulo), ciudad.nombre if ciudad else e.region,
            pais, e.tipo or e.categoria) if t]
        ids_img = imagenes_de(base, e.clave, ciudad, id_lugar, etiquetas)
        if id_lugar:
            lugar = {
                "_id": id_lugar,
                "nombre": re.sub(r"\s*\(.*?\)\s*$", "", base.titulo),
                "tipo": e.tipo,
                "descripcion": primer_parrafo(base.extracto, 500),
                "id_ciudad": id_ciudad,
                "imagenes": ids_img,
            }
            if base.coordenadas:
                lugar["ubicacion"] = _punto(base.coordenadas)
            ds.lugares.append(lugar)
        for pg in (es, en):
            agregar_doc(pg and _documento(pg, e.clave, "articulo", id_ciudad,
                                          None if ciudad else e.region, pais, e.categoria,
                                          ids_img, max_caracteres, ahora), pg)
    return ds


# --- validación, escritura y resumen --------------------------------------
def validar(ds: Dataset, schemas: dict, errores: Callable) -> list[str]:
    """Valida cada registro contra el $jsonSchema de su colección. Las imágenes
    se validan sin `embedding` ni `modelo`: los agrega el paso de CLIP."""
    esquema_img = copy.deepcopy(schemas["imagenes"])
    esquema_img["required"] = [r for r in esquema_img["required"] if r not in ("embedding", "modelo")]
    problemas = []
    for nombre, registros, esquema in (
        ("ciudades", ds.ciudades, schemas["ciudades"]),
        ("lugares", ds.lugares, schemas["lugares"]),
        ("documentos", ds.documentos, schemas["documentos"]),
        ("imagenes", ds.imagenes, esquema_img),
    ):
        for r in registros:
            for e in errores(r, esquema):
                problemas.append(f"{nombre} {r.get('titulo') or r.get('nombre') or r.get('ruta_archivo')}: {e}")
    return problemas


def escribir(ds: Dataset, destino: Path) -> dict[str, Path]:
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    archivos = {
        "ciudades": ds.ciudades, "lugares": ds.lugares, "documentos": ds.documentos,
        "imagenes_meta": ds.imagenes,
    }
    rutas = {}
    for nombre, registros in archivos.items():
        ruta = destino / f"{nombre}.json"
        ruta.write_text(json_util.dumps(registros, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        rutas[nombre] = ruta
    return rutas


def resumen(ds: Dataset) -> str:
    docs = ds.documentos
    colombia = sum(1 for d in docs if d["metadatos"].get("pais") == "Colombia")
    por = lambda campo: Counter(d[campo] for d in docs)  # noqa: E731
    longitudes = [len(d["contenido_texto"]) for d in docs] or [0]
    lineas = [
        f"- Documentos: **{len(docs)}** ({colombia} de Colombia, {len(docs) - colombia} del mundo)",
        f"- Por tipo: {dict(por('tipo'))}",
        f"- Por idioma: {dict(por('idioma'))}",
        f"- Longitud del texto: promedio {sum(longitudes) // len(longitudes)} caracteres, "
        f"máximo {max(longitudes)}",
        f"- Ciudades: **{len(ds.ciudades)}** | Lugares: **{len(ds.lugares)}** | "
        f"Imágenes: **{len(ds.imagenes)}**",
    ]
    años = Counter(d["fecha"].year for d in docs)
    lineas.append(f"- Año de la última edición de cada artículo: {dict(sorted(años.items()))}")
    return "\n".join(lineas)


def readme(ds: Dataset, ahora: datetime) -> str:
    """Texto de data/README.md: qué contiene el dataset, de dónde sale y cómo cargarlo."""
    licencias = Counter(i["licencia"] for i in ds.imagenes)
    faltantes = "\n".join(f"- {f}" for f in ds.faltantes) or "- (ninguno)"
    avisos = "\n".join(f"- {a}" for a in ds.advertencias) or "- (ninguna)"
    lic = "\n".join(f"  - {k}: {v}" for k, v in licencias.most_common()) or "  - (sin imágenes)"
    return f"""# Dataset de TurismoRAG

Generado el {ahora.date().isoformat()} con `scripts/construir_dataset.py`. No se edita a mano:
para cambiar su contenido se edita `src/turismorag/dataset/catalogo.py` y se vuelve a generar.

## Contenido
{resumen(ds)}

| Archivo | Colección | Notas |
|---|---|---|
| `ciudades.json` | `ciudades` | Ciudad, departamento o región, país, descripción y coordenadas |
| `lugares.json` | `lugares` | Atracciones (museos, parques, miradores...) enlazadas a su ciudad |
| `documentos.json` | `documentos` | Corpus del RAG: artículos de Wikipedia y guías de Wikivoyage |
| `imagenes_meta.json` | `imagenes` | Metadatos de las fotos. **Sin `embedding` ni `modelo`**: los agrega el paso de CLIP |
| `imagenes/*.jpg` | (disco) | Las fotos (no se suben al repositorio, ver `.gitignore`) |

Los `_id` son estables (derivados de una clave), por eso la carga se puede repetir sin duplicar.

## Fuentes y licencias
- **Texto**: Wikipedia y Wikivoyage, licencia **CC BY-SA 4.0**. Cada documento trae su URL en `fuente.url`
  y el campo `fecha` es la fecha de la última edición del artículo.
  Los textos se recortaron a unos 8000 caracteres (la introducción y las secciones más útiles para turismo).
- **Imágenes**: Wikimedia Commons, licencias libres. Cada registro de `imagenes_meta.json` incluye
  `autor`, `licencia` y `url_origen` (página de la foto), que hay que citar al usarlas. Licencias:
{lic}
- Cobertura: mayoría de Colombia (ciudades, atracciones, eventos y gastronomía) y una selección del mundo.

## Cómo cargarlo
```bash
docker compose run --rm jupyter python scripts/cargar_datos.py ciudades data/ciudades.json
docker compose run --rm jupyter python scripts/cargar_datos.py lugares data/lugares.json
docker compose run --rm jupyter python scripts/cargar_datos.py documentos data/documentos.json
```
Las imágenes se cargan después de calcular sus embeddings con CLIP (paso siguiente).

## Títulos del catálogo que no se encontraron
{faltantes}

## Advertencias
{avisos}
"""
