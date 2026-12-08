"""Carga un archivo JSON en una colección (con el validador de MongoDB activo).

Uso (desde la raíz del repositorio):

    docker compose run --rm jupyter python scripts/cargar_datos.py documentos data/documentos.json
    docker compose run --rm jupyter python scripts/cargar_datos.py imagenes data/imagenes.json

El JSON debe ser una lista de documentos en Extended JSON (con "_id": {"$oid": ...}
y fechas como {"$date": ...}), igual que los de esquema/ejemplos/. Es idempotente:
si el _id ya existe, el documento se reemplaza.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turismorag import config  # noqa: E402
from turismorag.db_init import conectar  # noqa: E402
from turismorag.ingesta import cargar_json  # noqa: E402
from turismorag.schemas import SCHEMAS  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Carga un JSON en una colección de TurismoRAG")
    p.add_argument("coleccion", choices=sorted(SCHEMAS))
    p.add_argument("archivo", type=Path)
    args = p.parse_args()

    cliente = conectar()
    res = cargar_json(cliente[config.nombre_bd()], args.coleccion, args.archivo)
    print(f"{res.coleccion}: {res.leidos} leídos, {res.guardados} guardados, "
          f"{len(res.rechazados)} rechazados")
    for motivo in res.rechazados[:20]:
        print(f"  ✗ {motivo}")
    return 1 if res.rechazados else 0


if __name__ == "__main__":
    sys.exit(main())
