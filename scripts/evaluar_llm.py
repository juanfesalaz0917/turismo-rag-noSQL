"""Evalúa las respuestas del LLM con cada estrategia de chunking (10 consultas).

Uso (desde la raíz del repositorio, con los chunks ya ingestados y GROQ_API_KEY en .env):

    docker compose run --rm jupyter python scripts/evaluar_llm.py

Genera con GROQ_MODEL (por defecto openai/gpt-oss-20b) y juzga con GROQ_MODEL_EVAL
(por defecto openai/gpt-oss-120b, un modelo distinto para que no se califique a sí
mismo). Guarda en MongoDB (`consultas` y `evaluaciones`) y en resultados/:
evaluacion_llm.json (todo, incluido el detalle del juez) y evaluacion_llm.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag import config  # noqa: E402
from turismorag.db_init import conectar  # noqa: E402
from turismorag.embeddings import Embebedor  # noqa: E402
from turismorag.evaluacion import tabla_markdown  # noqa: E402
from turismorag.evaluacion_llm import (  # noqa: E402
    METRICAS_LLM, ejecutar_evaluacion, guardar, promediar_llm,
)
from turismorag.llm import ClienteGroq  # noqa: E402
from turismorag.retrieval import Recuperador  # noqa: E402
from turismorag.schemas import ESTRATEGIAS_CHUNKING  # noqa: E402

MODELO_JUEZ = "openai/gpt-oss-120b"


def informe_markdown(filas: list[dict], corrida: str, generador: str, juez: str, modo: str, k: int) -> str:
    cols = ["consultas", *METRICAS_LLM, "latencia_ms"]
    texto = (f"# Evaluación de las respuestas del LLM por estrategia de chunking\n\n"
             f"Corrida {corrida} · generador `{generador}` · juez `{juez}` · modo {modo} · top-k = {k}\n\n"
             "## Promedio por estrategia\n\n" + tabla_markdown(promediar_llm(filas), ["estrategia", *cols]))
    texto += "\n## Por tipo de pregunta\n\n" + tabla_markdown(
        promediar_llm(filas, ("tipo_pregunta", "estrategia")), ["tipo_pregunta", "estrategia", *cols])
    texto += "\n## Detalle por consulta\n\n" + tabla_markdown(
        filas, ["id", "estrategia", *METRICAS_LLM, "latencia_ms"])
    texto += "\n## Respuestas\n"
    for f in filas:
        texto += (f"\n### {f['id']} · {f['estrategia']}\n\n**Pregunta:** {f['pregunta']}\n\n"
                  f"**Esperada:** {f['respuesta_esperada']}\n\n**Generada:** {f['respuesta']}\n")
    return texto


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluación de las respuestas del LLM por estrategia")
    p.add_argument("--consultas", type=Path, default=RAIZ / "consultas" / "consultas_chunking.json")
    p.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    p.add_argument("--estrategias", nargs="+", choices=ESTRATEGIAS_CHUNKING, default=ESTRATEGIAS_CHUNKING)
    p.add_argument("--modo", choices=["vectorial", "hibrida"], default="hibrida")
    p.add_argument("--k", type=int, default=None, help="por defecto el top_k del archivo de consultas")
    p.add_argument("--no-guardar", action="store_true", help="no escribir en MongoDB")
    args = p.parse_args()

    datos = json.loads(args.consultas.read_text(encoding="utf-8"))
    k = args.k or datos["top_k"]
    db = conectar()[config.nombre_bd()]
    generador = ClienteGroq()
    juez = ClienteGroq(modelo=config.obtener("GROQ_MODEL_EVAL", MODELO_JUEZ))
    recuperador = Recuperador(db, Embebedor())

    print(f"{len(datos['consultas'])} consultas × {len(args.estrategias)} estrategias · modo {args.modo} · k={k}")
    print(f"generador: {generador.modelo} · juez: {juez.modelo}")
    filas = ejecutar_evaluacion(datos["consultas"], args.estrategias, recuperador.buscar, generador, juez,
                                modo=args.modo, k=k)
    def escribir_json(corrida: str) -> None:
        (args.salida / "evaluacion_llm.json").write_text(json.dumps(
            {"corrida": corrida, "modelo_generador": generador.modelo, "modelo_juez": juez.modelo,
             "modo": args.modo, "k": k, "promedios": promediar_llm(filas), "filas": filas},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # primero el JSON: si falla MongoDB no se pierden las llamadas al LLM
    args.salida.mkdir(parents=True, exist_ok=True)
    escribir_json("sin guardar")
    corrida = "sin guardar" if args.no_guardar else guardar(db, filas, generador.modelo, juez.modelo)
    escribir_json(corrida)
    informe = informe_markdown(filas, corrida, generador.modelo, juez.modelo, args.modo, k)
    (args.salida / "evaluacion_llm.md").write_text(informe, encoding="utf-8")
    print("\n" + informe.split("## Por tipo")[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
