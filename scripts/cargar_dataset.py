"""Carga el dataset completo en MongoDB, en el orden de las referencias.

Uso (desde la raíz del repositorio):

    docker compose run --rm jupyter python scripts/cargar_dataset.py
    docker compose run --rm jupyter python scripts/ingestar_chunks.py   # luego, los chunks

Carga data/ciudades.json, lugares.json, documentos.json e imagenes.json (este
último lo genera scripts/embeber_imagenes.py). Es idempotente: reemplaza por `_id`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turismorag import config  # noqa: E402
from turismorag.db_init import conectar  # noqa: E402
from turismorag.ingesta import cargar_dataset  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(description="Carga el dataset en MongoDB")
    p.add_argument("--carpeta", type=Path, default=RAIZ / "data")
    args = p.parse_args()

    db = conectar()[config.nombre_bd()]
    resultados, ausentes = cargar_dataset(db, args.carpeta)
    hubo_error = False
    for r in resultados:
        print(f"{r.coleccion:<11}{r.leidos:>5} leídos {r.guardados:>5} guardados {len(r.rechazados):>3} rechazados")
        for m in r.rechazados[:20]:
            print(f"  ✗ {m}")
        hubo_error |= bool(r.rechazados)
    for a in ausentes:
        print(f"  (omitido) {a}")
    return 1 if hubo_error else 0


if __name__ == "__main__":
    sys.exit(main())
