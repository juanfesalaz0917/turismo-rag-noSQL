"""Genera los chunks (con embeddings) de la colección `documentos`.

Uso (desde la raíz del repositorio):

    docker compose run --rm jupyter python scripts/ingestar_chunks.py
    docker compose run --rm jupyter python scripts/ingestar_chunks.py --estrategias fixed-size sentence-aware

Opciones:
    --estrategias   cuáles usar (por defecto las tres)
    --no-reemplazar no borrar antes los chunks existentes (falla si ya existen)

Es idempotente: por defecto reemplaza los chunks de cada documento y estrategia.
La primera vez descarga el modelo de embeddings (~90 MB).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turismorag import config  # noqa: E402
from turismorag.db_init import conectar  # noqa: E402
from turismorag.embeddings import Embebedor  # noqa: E402
from turismorag.ingesta import ingestar  # noqa: E402
from turismorag.schemas import ESTRATEGIAS_CHUNKING  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Chunking + embeddings -> colección chunks")
    p.add_argument("--estrategias", nargs="+", choices=ESTRATEGIAS_CHUNKING,
                   default=ESTRATEGIAS_CHUNKING)
    p.add_argument("--no-reemplazar", action="store_true")
    args = p.parse_args()

    cliente = conectar()
    db = cliente[config.nombre_bd()]
    emb = Embebedor()
    print(f"Modelo de embeddings: {emb.nombre}")
    stats = ingestar(db, args.estrategias, emb, reemplazar=not args.no_reemplazar)

    print("\nResumen por estrategia")
    print(f"{'estrategia':<16}{'docs':>6}{'chunks':>8}{'tokens prom.':>14}{'caract. prom.':>15}")
    for s in stats.values():
        print(f"{s.estrategia:<16}{s.documentos:>6}{s.chunks:>8}"
              f"{s.tokens_promedio:>14.1f}{s.caracteres_promedio:>15.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
