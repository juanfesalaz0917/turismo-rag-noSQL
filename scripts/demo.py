"""Ejecuta la demostración de 5 consultas contra la API y guarda el resultado.

Con la API levantada (`docker compose up -d api`):

    docker compose run --rm jupyter python scripts/demo.py             # usa http://api:8000
    python scripts/demo.py --api http://localhost:8000                 # desde tu máquina

Escribe resultados/demo.json y resultados/demo.md (con las fotos enlazadas).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag.demo import ejecutar, informe_markdown  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Demostración de la API de TurismoRAG")
    p.add_argument("--api", default="http://api:8000")
    p.add_argument("--consultas", type=Path, default=RAIZ / "consultas" / "demo_consultas.json")
    p.add_argument("--salida", type=Path, default=RAIZ / "resultados")
    args = p.parse_args()

    consultas = json.loads(args.consultas.read_text(encoding="utf-8"))["consultas"]
    resultados = ejecutar(args.api, consultas)
    args.salida.mkdir(parents=True, exist_ok=True)
    (args.salida / "demo.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    informe = informe_markdown(resultados)
    (args.salida / "demo.md").write_text(informe, encoding="utf-8")
    print(informe)
    return 1 if any(r["error"] for r in resultados) else 0


if __name__ == "__main__":
    sys.exit(main())
