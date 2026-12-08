"""Verifica de punta a punta que la API funciona (casos correctos y errores).

Con la API levantada (`docker compose up -d api`):

    docker compose run --rm jupyter python scripts/probar_api.py                 # http://api:8000
    python scripts/probar_api.py --api http://localhost:8000                     # desde tu máquina

Solo usa la biblioteca estándar. Termina con código 1 si alguna comprobación falla.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag.dataset.construir import oid_estable  # noqa: E402

RESULTADOS: list[tuple[bool, str, str]] = []


def peticion(base, metodo, ruta, cuerpo=None, cabeceras=None, datos=None, timeout=120):
    """Devuelve (código, cabeceras, contenido ya decodificado si es JSON)."""
    if cuerpo is not None:
        datos = json.dumps(cuerpo).encode()
        cabeceras = {**(cabeceras or {}), "Content-Type": "application/json"}
    req = urllib.request.Request(base.rstrip("/") + ruta, data=datos, headers=cabeceras or {}, method=metodo)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            codigo, cab, crudo = r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        codigo, cab, crudo = e.code, e.headers, e.read()
    try:
        return codigo, cab, json.loads(crudo)
    except ValueError:
        return codigo, cab, crudo


def multipart(campo, nombre, contenido, tipo):
    frontera = uuid.uuid4().hex
    cuerpo = (f"--{frontera}\r\nContent-Disposition: form-data; name=\"{campo}\"; filename=\"{nombre}\"\r\n"
              f"Content-Type: {tipo}\r\n\r\n").encode() + contenido + f"\r\n--{frontera}--\r\n".encode()
    return cuerpo, {"Content-Type": f"multipart/form-data; boundary={frontera}"}


def comprobar(nombre, condicion, detalle=""):
    RESULTADOS.append((bool(condicion), nombre, "" if condicion else str(detalle)[:300]))
    print(("  ✅ " if condicion else "  ❌ ") + nombre + ("" if condicion else f"  → {str(detalle)[:200]}"))


def main() -> int:
    p = argparse.ArgumentParser(description="Verificación de punta a punta de la API")
    p.add_argument("--api", default="http://api:8000")
    p.add_argument("--sin-llm", action="store_true", help="omite las pruebas que llaman a Groq")
    args = p.parse_args()
    b = args.api

    print("Sistema")
    c, _, j = peticion(b, "GET", "/health")
    comprobar("GET /health responde ok", c == 200 and j.get("estado") == "ok", (c, j))
    c, _, j = peticion(b, "GET", "/ready")
    comprobar("GET /ready: MongoDB responde y hay chunks", c == 200 and j.get("chunks", 0) > 0, (c, j))
    c, _, j = peticion(b, "GET", "/openapi.json")
    rutas = set(j.get("paths", {})) if c == 200 else set()
    esperadas = {"/health", "/search", "/rag", "/search/imagenes", "/search/multimodal"}
    comprobar("OpenAPI documenta todos los endpoints", esperadas <= rutas, esperadas - rutas)
    hay_subida = "/search/imagenes/subir" in rutas
    comprobar("OpenAPI incluye la subida de imágenes", hay_subida, "falta python-multipart: docker compose build")
    comprobar("GET /docs (Swagger) responde", peticion(b, "GET", "/docs")[0] == 200)
    comprobar("ruta inexistente → 404", peticion(b, "GET", "/no-existe")[0] == 404)
    comprobar("método incorrecto → 405", peticion(b, "GET", "/search")[0] == 405)

    print("\n/search")
    for est in ("fixed-size", "sentence-aware"):
        for modo in ("vectorial", "hibrida"):
            c, _, j = peticion(b, "POST", "/search", {"consulta": "Feria de las Flores Medellín", "modo": modo,
                                                       "estrategia_chunking": est, "k": 5})
            ok = c == 200 and 0 < j["total"] <= 5 and j["total"] == len(j["resultados"])
            comprobar(f"{est} / {modo}: devuelve ≤5 resultados", ok, (c, j if c != 200 else ""))
            if ok:
                ps = [r["puntaje"] for r in j["resultados"]]
                comprobar(f"{est} / {modo}: ordenados por puntaje descendente", ps == sorted(ps, reverse=True), ps)
                comprobar(f"{est} / {modo}: sin embeddings en la respuesta",
                          all("embedding" not in r for r in j["resultados"]))
                comprobar(f"{est} / {modo}: solo chunks de la estrategia pedida",
                          all(r["estrategia_chunking"] == est for r in j["resultados"]))
    c, _, j = peticion(b, "POST", "/search", {"consulta": "Gold Museum Bogotá", "k": 5, "filtros": {"idioma": "en"}})
    comprobar("filtro idioma=en solo devuelve inglés", c == 200 and j["total"] > 0 and
              all(r["idioma"] == "en" for r in j["resultados"]), (c, j))
    c, _, j = peticion(b, "POST", "/search", {"consulta": "Cartagena", "k": 3, "filtros": {"tipo_documento": "guia"}})
    comprobar("filtro tipo_documento=guia funciona", c == 200 and j["total"] > 0, (c, j))
    c, _, j = peticion(b, "POST", "/search", {"consulta": "Cartagena", "k": 3,
                                              "filtros": {"fecha_desde": "2000-01-01", "fecha_hasta": "2030-12-31"}})
    comprobar("filtro por rango de fechas funciona", c == 200 and j["total"] > 0, (c, j))
    c, _, j = peticion(b, "POST", "/search", {"consulta": "Cartagena", "k": 3,
                                              "filtros": {"id_ciudad": "0" * 24}})
    comprobar("ciudad sin documentos → 200 y lista vacía", c == 200 and j["total"] == 0, (c, j))
    c, _, j = peticion(b, "POST", "/search", {"consulta": "ñandú, tildes: ¿qué pasó? 日本"})
    comprobar("consulta con tildes y unicode no rompe", c == 200, (c, j))

    print("\nValidación de entrada (todas deben dar 422)")
    malas = {
        "consulta vacía": {"consulta": ""},
        "sin consulta": {},
        "estrategia inventada": {"consulta": "x", "estrategia_chunking": "semantic"},
        "modo inventado": {"consulta": "x", "modo": "magico"},
        "k = 0": {"consulta": "x", "k": 0},
        "k = 21": {"consulta": "x", "k": 21},
        "id_ciudad inválido": {"consulta": "x", "filtros": {"id_ciudad": "abc"}},
        "idioma inválido": {"consulta": "x", "filtros": {"idioma": "fr"}},
        "fechas invertidas": {"consulta": "x", "filtros": {"fecha_desde": "2025-01-01", "fecha_hasta": "2024-01-01"}},
        "consulta de 1001 caracteres": {"consulta": "a" * 1001},
    }
    for nombre, cuerpo in malas.items():
        c, _, j = peticion(b, "POST", "/search", cuerpo)
        comprobar(f"/search rechaza: {nombre}", c == 422, (c, j))
    c, _, _ = peticion(b, "POST", "/search", datos=b"{no es json", cabeceras={"Content-Type": "application/json"})
    comprobar("/search rechaza JSON malformado", c == 422, c)

    print("\n/rag")
    if args.sin_llm:
        print("  (omitido: --sin-llm)")
    else:
        t0 = time.perf_counter()
        c, _, j = peticion(b, "POST", "/rag", {"pregunta": "¿En qué año y por quién fue fundada Cartagena de Indias?",
                                               "k": 5, "filtros": {"idioma": "es"}})
        comprobar("responde con texto y fuentes", c == 200 and j["respuesta"].strip() and len(j["fuentes"]) > 0, (c, j))
        if c == 200:
            comprobar("la respuesta menciona 1533", "1533" in j["respuesta"], j["respuesta"][:200])
            comprobar("informa el modelo del LLM", bool(j.get("modelo_llm")))
            print(f"     ({time.perf_counter() - t0:.1f} s) {j['respuesta'][:160]!r}")
        c, _, j = peticion(b, "POST", "/rag", {"pregunta": "¿Qué hay en Cartagena?", "filtros": {"id_ciudad": "0" * 24}})
        comprobar("sin contexto no llama al LLM y lo dice", c == 200 and j["fuentes"] == [] and
                  "No encontré" in j["respuesta"], (c, j))
        c, _, _ = peticion(b, "POST", "/rag", {"pregunta": ""})
        comprobar("/rag rechaza pregunta vacía (422)", c == 422, c)

    print("\nImágenes")
    c, _, j = peticion(b, "POST", "/search/imagenes", {"consulta": "tall wax palm trees in green mountains", "k": 3})
    ok = c == 200 and j["tipo_consulta"] == "texto" and 0 < j["total"] <= 3
    comprobar("texto→imagen devuelve fotos", ok, (c, j))
    ciudad = j["resultados"][0]["id_ciudad"] if ok else None
    if ok:
        ps = [r["puntaje"] for r in j["resultados"]]
        comprobar("texto→imagen ordenado por similitud", ps == sorted(ps, reverse=True), ps)
        comprobar("texto→imagen sin embeddings", all("embedding" not in r for r in j["resultados"]))
        c2, cab, _ = peticion(b, "GET", j["resultados"][0]["url"])
        comprobar("la url de cada foto se puede descargar (image/jpeg)", c2 == 200 and "image/jpeg" in cab.get("Content-Type", ""), (c2, cab.get("Content-Type")))
    c, _, j = peticion(b, "POST", "/search/imagenes", {"consulta": "city", "k": 5, "id_ciudad": ciudad})
    comprobar("filtro por ciudad solo devuelve esa ciudad", c == 200 and j["total"] > 0 and
              all(r["id_ciudad"] == ciudad for r in j["resultados"]), (c, j))
    cocora = str(oid_estable("img:valle_cocora.jpg"))
    c, _, j = peticion(b, "POST", "/search/imagenes", {"imagen_id": cocora, "k": 3})
    comprobar("imagen→imagen devuelve parecidas", c == 200 and j["tipo_consulta"] == "imagen" and j["total"] == 3, (c, j))
    if c == 200:
        comprobar("imagen→imagen no devuelve la propia foto", all(r["imagen_id"] != cocora for r in j["resultados"]))
    c, _, j = peticion(b, "POST", "/search/imagenes", {"imagen_id": "f" * 24})
    comprobar("imagen_id inexistente → 404", c == 404, (c, j))
    c, _, _ = peticion(b, "POST", "/search/imagenes", {"consulta": "x", "imagen_id": cocora})
    comprobar("consulta e imagen_id a la vez → 422", c == 422, c)
    c, _, _ = peticion(b, "POST", "/search/imagenes", {})
    comprobar("ni consulta ni imagen_id → 422", c == 422, c)
    comprobar("foto inexistente → 404", peticion(b, "GET", "/imagenes/no_existe.jpg")[0] == 404)

    if hay_subida:
        foto = RAIZ / "data" / "imagenes" / "valle_cocora.jpg"
        if foto.exists():
            cuerpo, cab = multipart("archivo", "foto.jpg", foto.read_bytes(), "image/jpeg")
            c, _, j = peticion(b, "POST", "/search/imagenes/subir?k=3", datos=cuerpo, cabeceras=cab)
            comprobar("subir una foto devuelve parecidas", c == 200 and j["total"] == 3, (c, j))
            if c == 200:
                comprobar("la foto subida se encuentra a sí misma primero", j["resultados"][0]["imagen_id"] == cocora,
                          j["resultados"][0]["imagen_id"])
        cuerpo, cab = multipart("archivo", "grande.jpg", b"0" * (5 * 1024 * 1024 + 10), "image/jpeg")
        c, _, j = peticion(b, "POST", "/search/imagenes/subir", datos=cuerpo, cabeceras=cab)
        comprobar("imagen de más de 5 MB → 413", c == 413, (c, j))
        cuerpo, cab = multipart("archivo", "malo.jpg", b"esto no es una imagen", "image/jpeg")
        c, _, j = peticion(b, "POST", "/search/imagenes/subir", datos=cuerpo, cabeceras=cab)
        comprobar("archivo que no es imagen → 422", c == 422, (c, j))
        cuerpo, cab = multipart("archivo", "nota.txt", b"hola", "text/plain")
        c, _, j = peticion(b, "POST", "/search/imagenes/subir", datos=cuerpo, cabeceras=cab)
        comprobar("tipo de archivo no permitido → 415", c == 415, (c, j))

    print("\n/search/multimodal")
    c, _, j = peticion(b, "POST", "/search/multimodal", {"consulta": "Carnaval de Barranquilla", "k_textos": 3, "k_imagenes": 3})
    comprobar("devuelve textos e imágenes", c == 200 and len(j["textos"]) == 3 and len(j["imagenes"]) == 3, (c, j))
    c, _, _ = peticion(b, "POST", "/search/multimodal", {"consulta": ""})
    comprobar("multimodal rechaza consulta vacía (422)", c == 422, c)

    print("\nRendimiento (consulta ya calentada)")
    tiempos = []
    for _ in range(3):
        t0 = time.perf_counter()
        peticion(b, "POST", "/search", {"consulta": "Valle de Cocora", "k": 5})
        tiempos.append((time.perf_counter() - t0) * 1000)
    mediana = sorted(tiempos)[1]
    comprobar(f"/search tarda < 2 s (mediana {mediana:.0f} ms)", mediana < 2000, tiempos)

    fallos = [r for r in RESULTADOS if not r[0]]
    print(f"\n{len(RESULTADOS) - len(fallos)}/{len(RESULTADOS)} comprobaciones correctas")
    for _, nombre, detalle in fallos:
        print(f"  ❌ {nombre}: {detalle}")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
