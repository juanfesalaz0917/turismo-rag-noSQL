"""Prueba los validadores contra el servidor MongoDB real.

Inserta 36 documentos de prueba (válidos e inválidos), comprueba que el
servidor acepte o rechace cada uno como se espera y borra los que entraron.

    docker compose run --rm jupyter python scripts/verificar_validaciones.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turismorag import config  # noqa: E402
from turismorag.casos_prueba import ejecutar_contra_mongo, imprimir_resultados  # noqa: E402
from turismorag.db_init import conectar  # noqa: E402


def main() -> int:
    db = conectar()[config.nombre_bd()]
    ok = imprimir_resultados(ejecutar_contra_mongo(db))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
