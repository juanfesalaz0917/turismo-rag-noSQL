"""Genera hoteles, restaurantes y eventos sintéticos para el dataset.

Uso (desde la raíz del repositorio):

    python scripts/construir_datos_sinteticos.py
    docker compose run --rm jupyter python scripts/cargar_dataset.py

Lee data/ciudades.json y escribe data/lugares_sinteticos.json y
data/eventos_sinteticos.json (Extended JSON). No toca lugares.json, así que
`construir_dataset.py` no los pisa. `cargar_dataset.py` los carga si existen.
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from bson import json_util  # noqa: E402

from turismorag.dataset.sinteticos import construir  # noqa: E402


def main() -> int:
    datos = RAIZ / "data"
    ciudades = json_util.loads((datos / "ciudades.json").read_text(encoding="utf-8"))
    lugares, eventos = construir(ciudades)
    for nombre, docs in (("lugares_sinteticos.json", lugares), ("eventos_sinteticos.json", eventos)):
        (datos / nombre).write_text(
            json_util.dumps(docs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{nombre}: {len(docs)} documentos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
