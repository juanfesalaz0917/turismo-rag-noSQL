"""Inicializa la base de datos TurismoRAG.

Uso (desde la raíz del repositorio):

    # Con Docker (recomendado): MongoDB Atlas Local ya está corriendo
    docker compose run --rm jupyter python scripts/init_db.py

    # Sin Docker, con un .env apuntando a Atlas (MONGO_MODO=atlas)
    python scripts/init_db.py

Opciones:
    --reset            borra y recrea las colecciones del proyecto (pide confirmación)
    --limpiar-antiguas borra las 12 colecciones de la Entrega 1 (pide confirmación)
    --si               no pedir confirmación (para usar con --reset en scripts)
    --sin-vectoriales  no crear los índices de Atlas Vector Search
    --no-esperar       no esperar a que los índices vectoriales queden READY
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turismorag import config  # noqa: E402
from turismorag.db_init import conectar, inicializar  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Inicializa la base de datos TurismoRAG")
    p.add_argument("--reset", action="store_true", help="borra y recrea las colecciones")
    p.add_argument("--limpiar-antiguas", action="store_true",
                   help="borra las colecciones de la Entrega 1 (nombres antiguos)")
    p.add_argument("--si", action="store_true", help="no pedir confirmación")
    p.add_argument("--sin-vectoriales", action="store_true")
    p.add_argument("--no-esperar", action="store_true")
    args = p.parse_args()

    uri = config.uri_mongo()
    print(f"Modo: {config.modo()} | BD: {config.nombre_bd()} | URI: {config.uri_sin_clave(uri)}")

    if (args.reset or args.limpiar_antiguas) and not args.si:
        que = "las colecciones del proyecto" if args.reset else ""
        if args.limpiar_antiguas:
            que = (que + " y " if que else "") + "las colecciones antiguas de la Entrega 1"
        r = input(f"⚠️  Se borrarán {que} de '{config.nombre_bd()}'. Escribe 'si' para seguir: ")
        if r.strip().lower() != "si":
            print("Cancelado.")
            return 1

    cliente = conectar(uri)
    print(f"✅ Conectado. MongoDB {cliente.server_info()['version']}")
    inicializar(
        cliente[config.nombre_bd()],
        reset=args.reset,
        borrar_antiguas=args.limpiar_antiguas,
        vectoriales=not args.sin_vectoriales,
        esperar_vectoriales=not args.no_esperar,
    )
    print("\n✅ Inicialización terminada")
    return 0


if __name__ == "__main__":
    sys.exit(main())
