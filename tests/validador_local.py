"""Evaluador local (sin servidor) del subconjunto de $jsonSchema que usa el proyecto.

Sirve para detectar errores en los esquemas y en los ejemplos antes de tener
MongoDB levantado. NO reemplaza la prueba real contra el servidor
(notebook o scripts/verificar_validaciones.py), que es la que cuenta.

Palabras clave soportadas: bsonType, enum, required, properties, items,
minItems, maxItems, minimum, maximum, minLength, pattern, oneOf.
"""
from __future__ import annotations

import datetime as dt
import re

from bson import Decimal128, Int64, ObjectId

ALIAS_NUMERO = {"int", "long", "double", "decimal"}


def tipo_bson(valor) -> str:
    if valor is None:
        return "null"
    if isinstance(valor, bool):          # antes que int: bool es subclase de int
        return "bool"
    if isinstance(valor, Int64):
        return "long"
    if isinstance(valor, int):
        return "int" if -(2**31) <= valor < 2**31 else "long"
    if isinstance(valor, float):
        return "double"
    if isinstance(valor, Decimal128):
        return "decimal"
    if isinstance(valor, str):
        return "string"
    if isinstance(valor, ObjectId):
        return "objectId"
    if isinstance(valor, dt.datetime):
        return "date"
    if isinstance(valor, dict):
        return "object"
    if isinstance(valor, list):
        return "array"
    return type(valor).__name__


def _tipo_ok(valor, esperado) -> bool:
    esperados = esperado if isinstance(esperado, list) else [esperado]
    t = tipo_bson(valor)
    return any(t == e or (e == "number" and t in ALIAS_NUMERO) for e in esperados)


def errores(valor, esquema: dict, ruta: str = "$") -> list[str]:
    errs: list[str] = []
    if "bsonType" in esquema and not _tipo_ok(valor, esquema["bsonType"]):
        return [f"{ruta}: tipo {tipo_bson(valor)} no es {esquema['bsonType']}"]
    if "enum" in esquema and valor not in esquema["enum"]:
        errs.append(f"{ruta}: {valor!r} no está en {esquema['enum']}")
    if isinstance(valor, (int, float)) and not isinstance(valor, bool):
        if "minimum" in esquema and valor < esquema["minimum"]:
            errs.append(f"{ruta}: {valor} < {esquema['minimum']}")
        if "maximum" in esquema and valor > esquema["maximum"]:
            errs.append(f"{ruta}: {valor} > {esquema['maximum']}")
    if isinstance(valor, str):
        if "minLength" in esquema and len(valor) < esquema["minLength"]:
            errs.append(f"{ruta}: longitud < {esquema['minLength']}")
        if "pattern" in esquema and not re.search(esquema["pattern"], valor):
            errs.append(f"{ruta}: no cumple el patrón")
    if isinstance(valor, list):
        if "minItems" in esquema and len(valor) < esquema["minItems"]:
            errs.append(f"{ruta}: {len(valor)} elementos < {esquema['minItems']}")
        if "maxItems" in esquema and len(valor) > esquema["maxItems"]:
            errs.append(f"{ruta}: {len(valor)} elementos > {esquema['maxItems']}")
        if "items" in esquema:
            for i, v in enumerate(valor):
                errs += errores(v, esquema["items"], f"{ruta}[{i}]")
    if isinstance(valor, dict):
        for campo in esquema.get("required", []):
            if campo not in valor:
                errs.append(f"{ruta}: falta el campo obligatorio '{campo}'")
        for campo, sub in esquema.get("properties", {}).items():
            if campo in valor:
                errs += errores(valor[campo], sub, f"{ruta}.{campo}")
    if "oneOf" in esquema:
        validas = sum(1 for sub in esquema["oneOf"] if not errores(valor, sub, ruta))
        if validas != 1:
            errs.append(f"{ruta}: cumple {validas} alternativas de oneOf (debe ser exactamente 1)")
    return errs
