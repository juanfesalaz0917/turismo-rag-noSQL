"""Compara las estrategias de chunking con las 10 consultas del proyecto.

Uso (desde la raíz del repositorio, con los chunks ya ingestados):

    docker compose run --rm jupyter python scripts/experimento_chunking.py

Escribe en resultados/: experimento_chunking.json (todo el detalle),
experimento_chunking.csv y experimento_chunking.md (tablas para el informe).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag import config  # noqa: E402
from turismorag.db_init import conectar  # noqa: E402
from turismorag.embeddings import Embebedor  # noqa: E402
from turismorag.evaluacion import (  # noqa: E402
    METRICAS, ejecutar_experimento, estadisticas_chunks, informe_markdown, promediar,
    tabla_estadisticas,
)
from turismorag.retrieval import Recuperador  # noqa: E402
from turismorag.schemas import ESTRATEGIAS_CHUNKING  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Experimento de chunking (10 consultas)")
    p.add_argument("--consultas", type=Path, default=RAIZ / "consultas" / "consultas_chunking.json")
    p.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    p.add_argument("--estrategias", nargs="+", choices=ESTRATEGIAS_CHUNKING, default=ESTRATEGIAS_CHUNKING)
    p.add_argument("--modos", nargs="+", choices=["vectorial", "hibrida"], default=["vectorial", "hibrida"])
    p.add_argument("--k", type=int, default=None, help="por defecto el top_k del archivo de consultas")
    p.add_argument("--repeticiones", type=int, default=3)
    args = p.parse_args()

    datos = json.loads(args.consultas.read_text(encoding="utf-8"))
    k = args.k or datos["top_k"]
    db = conectar()[config.nombre_bd()]
    faltan = [e for e in args.estrategias if db.chunks.count_documents({"estrategia_chunking": e}, limit=1) == 0]
    if faltan:
        print(f"No hay chunks de {faltan}. Ejecuta antes scripts/ingestar_chunks.py")
        return 1

    recuperador = Recuperador(db, Embebedor())
    print(f"{len(datos['consultas'])} consultas × {len(args.estrategias)} estrategias × {len(args.modos)} modos, k={k}")
    filas = ejecutar_experimento(recuperador.buscar, datos["consultas"], args.estrategias,
                                 args.modos, k=k, repeticiones=args.repeticiones)

    args.salida.mkdir(parents=True, exist_ok=True)
    (args.salida / "experimento_chunking.json").write_text(
        json.dumps({"k": k, "repeticiones": args.repeticiones, "filas": filas,
                    "promedios": promediar(filas)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.salida / "experimento_chunking.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "tipo_pregunta", "estrategia", "modo", *METRICAS])
        for r in filas:
            w.writerow([r["id"], r["tipo_pregunta"], r["estrategia"], r["modo"], *[r[m] for m in METRICAS]])
    estadisticas = estadisticas_chunks(db)
    (args.salida / "estadisticas_chunks.json").write_text(
        json.dumps(estadisticas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    informe = informe_markdown(filas, k, args.repeticiones)
    informe += "\n## Chunks generados por estrategia\n\n" + tabla_estadisticas(estadisticas)
    (args.salida / "experimento_chunking.md").write_text(informe, encoding="utf-8")
    print(informe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
