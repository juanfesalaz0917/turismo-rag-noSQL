"""Demostración de la Entrega 2: ejecuta consultas contra la API y arma un informe legible."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from bson import ObjectId

from .dataset.construir import oid_estable


class ErrorApi(RuntimeError):
    pass


def preparar_cuerpo(consulta: dict) -> dict:
    """Cuerpo de la petición. `imagen_de` (nombre de archivo del dataset) se traduce al
    `imagen_id` estable de esa foto, sin consultar la base de datos."""
    cuerpo = dict(consulta["cuerpo"])
    if consulta.get("imagen_de"):
        cuerpo["imagen_id"] = str(oid_estable(f"img:{consulta['imagen_de']}"))
    return cuerpo


def llamar_api(base: str, ruta: str, cuerpo: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + ruta, data=json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        detalle = e.read().decode(errors="replace")[:300]
        raise ErrorApi(f"HTTP {e.code} en {ruta}: {detalle}") from e
    except OSError as e:
        raise ErrorApi(f"No se pudo llegar a {base}{ruta}: {e}") from e


def ejecutar(base: str, consultas: list[dict], llamar=llamar_api) -> list[dict]:
    salida = []
    for q in consultas:
        cuerpo = preparar_cuerpo(q)
        t0 = time.perf_counter()
        try:
            respuesta, error = llamar(base, q["endpoint"], cuerpo), None
        except ErrorApi as e:
            respuesta, error = None, str(e)
        salida.append({**{k: q[k] for k in ("id", "modalidad", "endpoint", "descripcion")},
                       "peticion": cuerpo, "respuesta": respuesta, "error": error,
                       "tiempo_total_ms": round((time.perf_counter() - t0) * 1000, 1)})
    return salida


def _fragmento(texto: str, n: int = 220) -> str:
    texto = " ".join(texto.split())
    return texto if len(texto) <= n else texto[:n].rsplit(" ", 1)[0] + "…"


def _lineas_chunks(chunks: list[dict]) -> list[str]:
    return [f"{i}. **{c.get('titulo') or '—'}** (puntaje {c['puntaje']:.3f}): {_fragmento(c['chunk_texto'])}"
            for i, c in enumerate(chunks, 1)]


def _lineas_imagenes(imagenes: list[dict]) -> list[str]:
    return [f"{i}. ![{im['descripcion'][:60]}](../{im['ruta_archivo']}) **{im.get('ciudad') or '—'}** "
            f"(similitud {im['puntaje']:.3f}) · {_fragmento(im['descripcion'], 90)} · {im['licencia']}"
            for i, im in enumerate(imagenes, 1)]


def informe_markdown(resultados: list[dict]) -> str:
    texto = "# Demostración de la Entrega 2\n\nCada consulta se ejecutó contra la API REST.\n"
    for r in resultados:
        texto += f"\n## {r['id']} · {r['modalidad']}\n\n{r['descripcion']}\n\n"
        texto += f"`POST {r['endpoint']}`\n\n```json\n{json.dumps(r['peticion'], ensure_ascii=False, indent=2)}\n```\n\n"
        if r["error"]:
            texto += f"⚠️ **Error:** {r['error']}\n"
            continue
        resp = r["respuesta"]
        if "respuesta" in resp:
            texto += f"**Respuesta del LLM** ({resp['modelo_llm']}):\n\n> {resp['respuesta']}\n\n**Fuentes:**\n\n"
            texto += "\n".join(_lineas_chunks(resp["fuentes"])) + "\n"
        elif "textos" in resp:
            texto += "**Texto:**\n\n" + "\n".join(_lineas_chunks(resp["textos"]))
            texto += "\n\n**Imágenes:**\n\n" + "\n".join(_lineas_imagenes(resp["imagenes"])) + "\n"
        elif r["endpoint"] == "/search":
            texto += "\n".join(_lineas_chunks(resp["resultados"])) + "\n"
        else:
            texto += "\n".join(_lineas_imagenes(resp["resultados"])) + "\n"
        texto += f"\n_Latencia de la API: {resp.get('latencia_ms', '—')} ms · tiempo total: {r['tiempo_total_ms']} ms_\n"
    return texto
