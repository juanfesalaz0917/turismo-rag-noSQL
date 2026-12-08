"""Experimento de chunking: mide qué estrategia recupera mejor las 10 consultas.

Para cada consulta, estrategia y modo (vectorial o híbrida) se recuperan los
`k` primeros chunks y se calcula:

  - hit@k:      1 si algún chunk viene de un documento relevante.
  - MRR:        1 / posición del primer chunk de un documento relevante.
  - precision@k: fracción de los k chunks que vienen de documentos relevantes.
  - recall@k:   fracción de los documentos relevantes que aparecen en el top-k
                (en consultas de un solo documento coincide con hit@k).
  - evidencia:  fracción de las frases clave de la respuesta que aparecen en el
                texto de los k chunks. Mide si el CHUNK conserva el dato, que es lo
                que de verdad distingue una estrategia de otra (el documento puede
                ser el correcto y aun así el corte dejar la respuesta partida).
  - latencia:   mediana en ms de la recuperación completa (incluye el embedding
                de la consulta), sin contar una llamada de calentamiento.

Los documentos relevantes son `docs_relevantes` o, si no hay, `doc_id_esperado`.
"""
from __future__ import annotations

import re
import statistics
import time
from collections import defaultdict
from typing import Callable

METRICAS = ("hit", "mrr", "precision", "recall", "evidencia", "latencia_ms")


def _normalizar(texto: str) -> str:
    return re.sub(r"\s+", " ", texto.lower()).strip()


def relevantes(consulta: dict) -> list[str]:
    return list(consulta.get("docs_relevantes") or [consulta["doc_id_esperado"]])


def evaluar_resultados(consulta: dict, resultados: list[dict], k: int) -> dict:
    """Métricas de UNA recuperación (sin la latencia)."""
    rel = set(relevantes(consulta))
    top = resultados[:k]
    aciertos = [r["doc_id"] in rel for r in top]
    primero = next((i for i, a in enumerate(aciertos, 1) if a), None)
    encontrados = {r["doc_id"] for r in top} & rel
    texto = _normalizar(" ".join(r["chunk_texto"] for r in top))
    frases = consulta.get("evidencia") or []
    return {
        "hit": 1.0 if primero else 0.0,
        "mrr": 1.0 / primero if primero else 0.0,
        "precision": sum(aciertos) / k,
        "recall": len(encontrados) / len(rel),
        "evidencia": (sum(_normalizar(f) in texto for f in frases) / len(frases)) if frases else 0.0,
    }


def ejecutar_experimento(
    buscar: Callable[..., list[dict]],
    consultas: list[dict],
    estrategias: list[str],
    modos: list[str],
    k: int = 5,
    repeticiones: int = 3,
    reloj: Callable[[], float] = time.perf_counter,
) -> list[dict]:
    """Una fila por (consulta, estrategia, modo). `buscar` tiene la firma de
    `Recuperador.buscar`: (consulta, modo, estrategia, k, filtros)."""
    filas = []
    for q in consultas:
        for estrategia in estrategias:
            for modo in modos:
                def una_vez():
                    return buscar(q["pregunta"], modo=modo, estrategia=estrategia, k=k,
                                  filtros=q.get("filtros") or None)

                una_vez()  # calentamiento: carga del modelo, caché de MongoDB
                tiempos, resultados = [], []
                for _ in range(max(1, repeticiones)):
                    t0 = reloj()
                    resultados = una_vez()
                    tiempos.append((reloj() - t0) * 1000)
                fila = evaluar_resultados(q, resultados, k)
                fila.update(
                    id=q["id"], tipo_pregunta=q.get("tipo_pregunta"), estrategia=estrategia,
                    modo=modo, latencia_ms=round(statistics.median(tiempos), 1),
                    documentos_recuperados=[r["titulo"] for r in resultados[:k]],
                )
                filas.append(fila)
    return filas


def promediar(filas: list[dict], por: tuple[str, ...] = ("estrategia", "modo")) -> list[dict]:
    """Promedio de cada métrica agrupando por las claves de `por`."""
    grupos: dict[tuple, list[dict]] = defaultdict(list)
    for f in filas:
        grupos[tuple(f[c] for c in por)].append(f)
    salida = []
    for clave, fs in grupos.items():
        fila = dict(zip(por, clave))
        fila["consultas"] = len(fs)
        for m in METRICAS:
            fila[m] = round(sum(f[m] for f in fs) / len(fs), 3)
        salida.append(fila)
    return sorted(salida, key=lambda r: tuple(str(r[c]) for c in por))


def tabla_markdown(filas: list[dict], columnas: list[str]) -> str:
    cab = "| " + " | ".join(columnas) + " |\n|" + "|".join("---" for _ in columnas) + "|\n"
    cuerpo = ""
    for f in filas:
        cuerpo += "| " + " | ".join(f"{f[c]:.3f}" if isinstance(f[c], float) else str(f[c]) for c in columnas) + " |\n"
    return cab + cuerpo


def estadisticas_chunks(db) -> list[dict]:
    """Chunks generados y longitud promedio por estrategia (consulta a MongoDB)."""
    pipeline = [
        {"$group": {"_id": "$estrategia_chunking", "chunks": {"$sum": 1},
                    "tokens_promedio": {"$avg": "$num_tokens"},
                    "caracteres_promedio": {"$avg": {"$strLenCP": "$chunk_texto"}}}},
        {"$sort": {"_id": 1}},
    ]
    return [
        {"estrategia": g["_id"], "chunks": g["chunks"],
         "tokens_promedio": round(g["tokens_promedio"], 1),
         "caracteres_promedio": round(g["caracteres_promedio"], 1)}
        for g in db.chunks.aggregate(pipeline)
    ]


def tabla_estadisticas(filas: list[dict]) -> str:
    return tabla_markdown(filas, ["estrategia", "chunks", "tokens_promedio", "caracteres_promedio"])


def informe_markdown(filas: list[dict], k: int, repeticiones: int) -> str:
    promedio = promediar(filas)
    cols = ["estrategia", "modo", "consultas", "hit", "mrr", "precision", "recall", "evidencia", "latencia_ms"]
    texto = (
        f"# Experimento de chunking\n\nTop-k = {k}. Latencia: mediana de {repeticiones} ejecuciones por consulta.\n\n"
        "## Promedio por estrategia y modo\n\n" + tabla_markdown(promedio, cols)
    )
    por_tipo = promediar(filas, ("tipo_pregunta", "estrategia", "modo"))
    texto += "\n## Por tipo de pregunta\n\n" + tabla_markdown(
        por_tipo, ["tipo_pregunta", "estrategia", "modo", "consultas", "hit", "precision", "evidencia"])
    texto += "\n## Detalle por consulta (modo híbrido)\n\n" + tabla_markdown(
        [f for f in filas if f["modo"] == "hibrida"],
        ["id", "estrategia", "hit", "mrr", "precision", "recall", "evidencia", "latencia_ms"])
    return texto
