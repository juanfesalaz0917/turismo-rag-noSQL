"""Calcula los embeddings CLIP de las fotos y genera data/imagenes.json.

Uso (desde la raíz del repositorio, después de construir_dataset.py):

    docker compose run --rm jupyter python scripts/embeber_imagenes.py

Lee data/imagenes_meta.json y las fotos de data/imagenes/, y escribe
data/imagenes.json con `embedding` (512) y `modelo`, listo para cargar.
La primera vez descarga el modelo CLIP (~600 MB).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bson import json_util  # noqa: E402

from turismorag.imagenes import EmbebedorCLIP, preparar_imagenes  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(description="Embeddings CLIP de las imágenes del dataset")
    p.add_argument("--entrada", type=Path, default=RAIZ / "data" / "imagenes_meta.json")
    p.add_argument("--salida", type=Path, default=RAIZ / "data" / "imagenes.json")
    args = p.parse_args()

    if not args.entrada.is_file():
        print(f"No existe {args.entrada}. Ejecuta antes scripts/construir_dataset.py")
        return 1
    meta = json_util.loads(args.entrada.read_text(encoding="utf-8"))
    emb = EmbebedorCLIP()
    print(f"Modelo: {emb.nombre}  |  imágenes: {len(meta)}")
    registros, faltantes = preparar_imagenes(meta, RAIZ, emb)
    args.salida.write_text(json_util.dumps(registros, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(registros)} imágenes con embedding -> {args.salida}")
    for f in faltantes:
        print(f"  ✗ {f}")
    return 1 if faltantes else 0


if __name__ == "__main__":
    sys.exit(main())
