"""Genera el dataset (ciudades, lugares, documentos e imágenes) desde Wikimedia.

Necesita internet (Wikipedia, Wikivoyage y Commons). Uso, desde la raíz del repositorio:

    docker compose run --rm jupyter python scripts/construir_dataset.py --limite 3   # prueba rápida
    docker compose run --rm jupyter python scripts/construir_dataset.py              # completo

Resultado en data/: ciudades.json, lugares.json, documentos.json, imagenes_meta.json,
README.md (resumen, licencias y títulos no encontrados) e imagenes/*.jpg.
Las respuestas de las APIs se guardan en data/raw/cache (ignorado por git): repetir el
script no vuelve a pedirlas. Usa --sin-cache para forzarlo.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "tests"))

from turismorag.dataset.catalogo import validar_catalogo  # noqa: E402
from turismorag.dataset.construir import construir, escribir, readme, resumen, validar  # noqa: E402
from turismorag.dataset.mediawiki import ClienteMediaWiki  # noqa: E402
from turismorag.schemas import SCHEMAS  # noqa: E402

MIN_DOCUMENTOS, MIN_IMAGENES = 100, 50  # requisitos de la Entrega 2


def main() -> int:
    p = argparse.ArgumentParser(description="Construye el dataset de TurismoRAG desde Wikimedia")
    p.add_argument("--salida", type=Path, default=RAIZ / "data")
    p.add_argument("--max-caracteres", type=int, default=8000, help="tope de texto por documento")
    p.add_argument("--max-imagenes", type=int, default=120)
    p.add_argument("--imagenes-por-pagina", type=int, default=1)
    p.add_argument("--sin-imagenes", action="store_true", help="no descargar fotos")
    p.add_argument("--limite", type=int, help="solo las primeras N ciudades y N entradas (prueba)")
    p.add_argument("--sin-cache", action="store_true")
    p.add_argument("--pausa", type=float, default=0.25, help="segundos entre peticiones")
    args = p.parse_args()

    errores_catalogo = validar_catalogo()
    if errores_catalogo:
        print("Catálogo inconsistente:\n  " + "\n  ".join(errores_catalogo))
        return 2

    cliente = ClienteMediaWiki(
        cache_dir=None if args.sin_cache else args.salida / "raw" / "cache", pausa=args.pausa
    )
    ahora = datetime.now(timezone.utc)
    ds = construir(
        cliente,
        max_caracteres=args.max_caracteres,
        max_imagenes=args.max_imagenes,
        imagenes_por_pagina=args.imagenes_por_pagina,
        dir_imagenes=None if args.sin_imagenes else args.salida / "imagenes",
        ahora=ahora,
        limite=args.limite,
    )

    from validador_local import errores  # tests/validador_local.py

    problemas = validar(ds, SCHEMAS, errores)
    escribir(ds, args.salida)
    (args.salida / "README.md").write_text(readme(ds, ahora), encoding="utf-8")

    print("\n" + resumen(ds))
    if ds.faltantes:
        print(f"\n⚠️  {len(ds.faltantes)} títulos no encontrados (ver data/README.md)")
    if problemas:
        print(f"\n❌ {len(problemas)} registros no cumplen el esquema:")
        for x in problemas[:15]:
            print("  ", x)
        return 1
    if args.limite is None and (len(ds.documentos) < MIN_DOCUMENTOS or
                                (not args.sin_imagenes and len(ds.imagenes) < MIN_IMAGENES)):
        print(f"\n❌ No se llegó al mínimo ({MIN_DOCUMENTOS} documentos, {MIN_IMAGENES} imágenes). "
              "Revisa los títulos no encontrados.")
        return 1
    print(f"\n✅ Dataset escrito en {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
