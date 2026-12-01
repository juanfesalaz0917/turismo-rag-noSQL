"""Comprueba la conexión a MongoDB (Docker local o Atlas) sin mostrar credenciales.

    python scripts/probar_conexion.py
    docker compose run --rm jupyter python scripts/probar_conexion.py

No modifica nada: solo hace ping, lee la versión y lista nombres de colecciones.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from turismorag import config  # noqa: E402
from turismorag.db_init import conectar  # noqa: E402
from turismorag.schemas import COLECCIONES, COLECCIONES_ANTIGUAS  # noqa: E402


def main() -> int:
    try:
        modo = config.modo()
        uri = config.uri_mongo()
    except (RuntimeError, ValueError) as e:
        print(f"❌ Configuración: {e}")
        return 1

    print(f"Modo: {modo}")
    print(f"URI : {config.uri_sin_clave(uri)}")
    try:
        cliente = conectar(uri, intentos=2, espera=2)
    except ConnectionError as e:
        print(f"❌ No hay conexión: {e}")
        if modo == "atlas":
            print("   Revisa: MONGO_CLUSTER (solo el host), usuario y clave en Database Access,"
                  "\n   y que tu IP esté en Network Access.")
        return 1

    print(f"✅ Ping correcto. Versión del servidor: {cliente.server_info()['version']}")
    db = cliente[config.nombre_bd()]
    existentes = set(db.list_collection_names())
    nuevas = [c for c in COLECCIONES if c in existentes]
    faltan = [c for c in COLECCIONES if c not in existentes]
    antiguas = [c for c in COLECCIONES_ANTIGUAS if c in existentes]

    print(f"Base '{db.name}': colecciones nuevas presentes {len(nuevas)}/{len(COLECCIONES)}")
    print(f"  faltan: {', '.join(faltan) if faltan else 'ninguna'}")
    print(f"  antiguas (Entrega 1) presentes: {', '.join(antiguas) if antiguas else 'ninguna'}")
    if antiguas:
        print("  → para borrarlas: python scripts/init_db.py --limpiar-antiguas")
    cliente.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
