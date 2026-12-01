"""Casos de prueba de los validadores.

Cada caso toma un documento de esquema/ejemplos/ y, si hace falta, lo
modifica para romper una regla. Los mismos casos se usan en:
  - tests/test_esquemas.py   (prueba local, sin base de datos)
  - el notebook y scripts/verificar_validaciones.py (contra MongoDB real)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from bson import ObjectId, json_util

from .config import RAIZ_REPO

DIR_EJEMPLOS = RAIZ_REPO / "esquema" / "ejemplos"


def cargar_ejemplos(directorio: Path = DIR_EJEMPLOS) -> dict[str, list[dict]]:
    """Lee los ejemplos Extended JSON y los convierte a tipos BSON."""
    return {
        p.stem: json_util.loads(p.read_text(encoding="utf-8"))
        for p in sorted(directorio.glob("*.json"))
    }


@dataclass
class Caso:
    id: str
    descripcion: str
    coleccion: str
    documento: dict
    debe_pasar: bool


def _caso(ej, id_, desc, coleccion, indice, cambio: Callable[[dict], None] | None, pasa):
    doc = copy.deepcopy(ej[coleccion][indice])
    doc["_id"] = ObjectId()  # _id nuevo: los casos no chocan entre sí
    if cambio:
        cambio(doc)
    return Caso(id_, desc, coleccion, doc, pasa)


def _sin(campo):
    return lambda d: d.pop(campo)


def _poner(campo, valor):
    return lambda d: d.__setitem__(campo, valor)


def construir_casos(ej: dict[str, list[dict]] | None = None) -> list[Caso]:
    ej = ej or cargar_ejemplos()
    # índices dentro de lugares.json y documentos.json
    HOTEL, REST, MUSEO = 0, 1, 2
    NOTICIA, GUIA_EN, ARTICULO = 0, 1, 2

    def muchos_indicadores(d):
        d["indicadores"] = [
            {"tipo": f"t{i % 6}", "valor": 1.0, "anio": 2020 + i % 5} for i in range(31)
        ]

    def muchas_consultas(d):
        base = d["consultas_recientes"][0]
        d["consultas_recientes"] = [dict(base, id_consulta=ObjectId()) for _ in range(21)]

    def embedding_con_texto(d):
        d["embedding"] = d["embedding"][:383] + ["... 384 valores"]

    c = [
        _caso(ej, "C01", "Ciudad válida", "ciudades", 0, None, True),
        _caso(ej, "C02", "Ciudad sin país", "ciudades", 0, _sin("pais"), False),
        _caso(ej, "C03", "Ciudad con 31 indicadores (máx. 30)", "ciudades", 0, muchos_indicadores, False),
        _caso(ej, "L01", "Hotel válido con precio entero 350000", "lugares", HOTEL, None, True),
        _caso(ej, "L02", "Hotel sin estrellas", "lugares", HOTEL, _sin("estrellas"), False),
        _caso(ej, "L03", "Hotel con 6 estrellas", "lugares", HOTEL, _poner("estrellas", 6), False),
        _caso(ej, "L04", "Restaurante válido", "lugares", REST, None, True),
        _caso(ej, "L05", "Restaurante sin tipo_comida", "lugares", REST, _sin("tipo_comida"), False),
        _caso(ej, "L06", "Museo válido sin precio_promedio", "lugares", MUSEO, None, True),
        _caso(ej, "L07", "Lugar con tipo no permitido", "lugares", MUSEO, _poner("tipo", "discoteca"), False),
        _caso(ej, "E01", "Evento válido", "eventos", 0, None, True),
        _caso(ej, "E02", "Evento con fecha como texto", "eventos", 0, _poner("fecha_inicio", "2026-08-01"), False),
        _caso(ej, "D01", "Noticia válida", "documentos", NOTICIA, None, True),
        _caso(ej, "D02", "Guía en inglés con otros metadatos", "documentos", GUIA_EN, None, True),
        _caso(ej, "D03", "Artículo regional con id_ciudad null", "documentos", ARTICULO, None, True),
        _caso(ej, "D04", "Documento con idioma 'fr'", "documentos", NOTICIA, _poner("idioma", "fr"), False),
        _caso(ej, "D05", "Documento sin fecha", "documentos", NOTICIA, _sin("fecha"), False),
        _caso(ej, "D06", "Documento de tipo desconocido", "documentos", NOTICIA, _poner("tipo", "tweet"), False),
        _caso(ej, "I01", "Imagen válida (embedding 512)", "imagenes", 0, None, True),
        _caso(ej, "I02", "Imagen sin embedding", "imagenes", 0, _sin("embedding"), False),
        _caso(ej, "K01", "Chunk válido", "chunks", 0, None, True),
        _caso(ej, "K02", "Chunk sin idioma (campo de filtro)", "chunks", 0, _sin("idioma"), False),
        _caso(ej, "K03", "Chunk sin fecha (campo de filtro)", "chunks", 0, _sin("fecha"), False),
        _caso(ej, "K04", "Chunk con 383 dimensiones", "chunks", 0,
              lambda d: d.__setitem__("embedding", d["embedding"][:383]), False),
        _caso(ej, "K05", "Chunk con un texto dentro del vector", "chunks", 0, embedding_con_texto, False),
        _caso(ej, "K06", "Chunk con vector de enteros", "chunks", 0, _poner("embedding", [0] * 384), False),
        _caso(ej, "K07", "Chunk con estrategia inventada", "chunks", 0,
              _poner("estrategia_chunking", "inventada"), False),
        _caso(ej, "K08", "Chunk de 300 tokens (el modelo solo ve 256)", "chunks", 0,
              _poner("num_tokens", 300), False),
        _caso(ej, "U01", "Usuario válido", "usuarios", 0, None, True),
        _caso(ej, "U02", "Usuario con 21 consultas recientes (máx. 20)", "usuarios", 0, muchas_consultas, False),
        _caso(ej, "U03", "Usuario con email inválido", "usuarios", 0, _poner("email", "sin-arroba"), False),
        _caso(ej, "Q01", "Consulta válida", "consultas", 0, None, True),
        _caso(ej, "Q02", "Consulta con endpoint inexistente", "consultas", 0, _poner("endpoint", "/chat"), False),
        _caso(ej, "V01", "Evaluación válida", "evaluaciones", 0, None, True),
        _caso(ej, "V02", "Evaluación con faithfulness entero 1", "evaluaciones", 0, _poner("faithfulness", 1), True),
        _caso(ej, "V03", "Evaluación con faithfulness 1.2", "evaluaciones", 0, _poner("faithfulness", 1.2), False),
    ]
    # Los emails y (pais, nombre) son únicos: se cambian en los casos válidos
    for caso in c:
        if caso.coleccion == "usuarios" and caso.id != "U03":
            caso.documento["email"] = f"prueba.{caso.id.lower()}@ejemplo.org"
        if caso.coleccion == "ciudades":
            caso.documento["nombre"] = f"{caso.documento['nombre']} ({caso.id})"
    return c


def ejecutar_contra_mongo(db, casos: list[Caso] | None = None, limpiar: bool = True) -> list[dict]:
    """Inserta cada caso en MongoDB y comprueba si el servidor lo acepta o lo rechaza."""
    from pymongo.errors import WriteError

    casos = casos or construir_casos()
    resultados = []
    for caso in casos:
        col = db[caso.coleccion]
        try:
            col.insert_one(caso.documento)
            aceptado, detalle = True, ""
            if limpiar:
                col.delete_one({"_id": caso.documento["_id"]})
        except WriteError as e:
            aceptado, detalle = False, f"código {e.code}"
        resultados.append({
            "id": caso.id, "descripcion": caso.descripcion, "coleccion": caso.coleccion,
            "esperado": "acepta" if caso.debe_pasar else "rechaza",
            "obtenido": "acepta" if aceptado else "rechaza",
            "ok": aceptado == caso.debe_pasar, "detalle": detalle,
        })
    return resultados


def imprimir_resultados(resultados: list[dict]) -> bool:
    for r in resultados:
        marca = "✅" if r["ok"] else "❌"
        print(f"{marca} {r['id']:<4} {r['coleccion']:<12} esperado={r['esperado']:<8} "
              f"obtenido={r['obtenido']:<8} {r['descripcion']}")
    bien = sum(r["ok"] for r in resultados)
    print(f"\n{bien}/{len(resultados)} casos con el resultado esperado")
    return bien == len(resultados)
