"""Lógica de inicialización: conexión, colecciones, validadores e índices.

Se puede ejecutar varias veces sin romper nada (es idempotente):
  - si una colección ya existe, se le actualiza el validador con `collMod`;
  - los índices se sincronizan: se crean los que faltan y se borran los que
    no están en `indexes.py`;
  - los índices vectoriales se crean o se actualizan si cambió su definición.
Solo con `reset=True` se borran las colecciones del proyecto (nunca toda la
base de datos ni colecciones ajenas).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import OperationFailure, PyMongoError
from pymongo.operations import SearchIndexModel

from . import config
from .indexes import INDICES, INDICES_VECTORIALES
from .schemas import COLECCIONES_ANTIGUAS, SCHEMAS, VALIDATION_ACTION, VALIDATION_LEVEL


def log(msg: str) -> None:
    print(msg, flush=True)


# --- conexión -------------------------------------------------------------
def conectar(uri: str | None = None, intentos: int = 30, espera: float = 3.0) -> MongoClient:
    """Conecta y hace ping. Reintenta porque el contenedor de MongoDB tarda
    unos segundos en arrancar cuando se levanta con Docker Compose."""
    uri = uri or config.uri_mongo()
    ultimo_error: Exception | None = None
    for i in range(1, intentos + 1):
        try:
            cliente = MongoClient(uri, serverSelectionTimeoutMS=5000)
            cliente.admin.command("ping")
            return cliente
        except PyMongoError as e:
            ultimo_error = e
            log(f"  … MongoDB aún no responde (intento {i}/{intentos})")
            time.sleep(espera)
    raise ConnectionError(f"No se pudo conectar a {config.uri_sin_clave(uri)}: {ultimo_error}")


# --- colecciones y validadores -------------------------------------------
def crear_colecciones(db: Database, reset: bool = False) -> None:
    existentes = set(db.list_collection_names())
    if reset:
        for nombre in SCHEMAS:
            if nombre in existentes:
                db.drop_collection(nombre)
                log(f"  🗑️  {nombre} eliminada (--reset)")
        existentes = set(db.list_collection_names())

    for nombre, esquema in SCHEMAS.items():
        validador = {"$jsonSchema": esquema}
        if nombre in existentes:
            db.command(
                "collMod", nombre,
                validator=validador,
                validationLevel=VALIDATION_LEVEL,
                validationAction=VALIDATION_ACTION,
            )
            log(f"  🔁 {nombre}: validador actualizado")
        else:
            db.create_collection(
                nombre,
                validator=validador,
                validationLevel=VALIDATION_LEVEL,
                validationAction=VALIDATION_ACTION,
            )
            log(f"  ✅ {nombre}: creada con validador")


# --- colecciones antiguas (Entrega 1) -------------------------------------
def antiguas_presentes(db: Database) -> list[str]:
    existentes = set(db.list_collection_names())
    return [n for n in COLECCIONES_ANTIGUAS if n in existentes]


def borrar_colecciones_antiguas(db: Database) -> list[str]:
    """Borra SOLO los 12 nombres de la Entrega 1; nunca toca otras colecciones."""
    borradas = []
    for nombre in antiguas_presentes(db):
        db.drop_collection(nombre)
        log(f"  🗑️  {nombre} (antigua) eliminada")
        borradas.append(nombre)
    if not borradas:
        log("  ✔️  No hay colecciones antiguas")
    return borradas


# --- índices normales -----------------------------------------------------
def crear_indices(db: Database) -> None:
    for coleccion, especificaciones in INDICES.items():
        col = db[coleccion]
        esperados = {opciones["name"] for _, opciones in especificaciones}
        # 1) borrar índices que no están en la definición (salvo _id_)
        for idx in col.list_indexes():
            if idx["name"] != "_id_" and idx["name"] not in esperados:
                col.drop_index(idx["name"])
                log(f"  🗑️  {coleccion}.{idx['name']} eliminado (no está en indexes.py)")
        # 2) crear (o recrear si cambió la definición)
        for claves, opciones in especificaciones:
            try:
                col.create_index(claves, **opciones)
            except OperationFailure as e:
                if e.code in (85, 86):  # IndexOptionsConflict / IndexKeySpecsConflict
                    col.drop_index(opciones["name"])
                    col.create_index(claves, **opciones)
                else:
                    raise
            log(f"  ✅ {coleccion}.{opciones['name']}")


# --- índices vectoriales --------------------------------------------------
def _buscar_indice_vectorial(col, nombre: str) -> dict | None:
    for idx in col.list_search_indexes():
        if idx.get("name") == nombre:
            return idx
    return None


def crear_indices_vectoriales(db: Database, esperar: bool = True, timeout: int = 300) -> dict:
    """Crea los índices de Atlas Vector Search. Devuelve {nombre: estado}."""
    estados: dict[str, str] = {}
    for coleccion, (nombre, definicion) in INDICES_VECTORIALES.items():
        col = db[coleccion]
        for intento in range(1, 13):  # mongot puede tardar en estar listo
            try:
                actual = _buscar_indice_vectorial(col, nombre)
                if actual is None:
                    col.create_search_index(
                        SearchIndexModel(definition=definicion, name=nombre, type="vectorSearch")
                    )
                    log(f"  ✅ {coleccion}.{nombre}: creado")
                elif actual.get("latestDefinition") != definicion:
                    col.update_search_index(nombre, definicion)
                    log(f"  🔁 {coleccion}.{nombre}: definición actualizada")
                else:
                    log(f"  ✔️  {coleccion}.{nombre}: ya existía igual")
                break
            except OperationFailure as e:
                if intento == 12:
                    log(f"  ❌ {coleccion}.{nombre}: {e}")
                    estados[nombre] = "ERROR"
                    break
                log(f"  … búsqueda vectorial aún no disponible ({e.code}); reintento {intento}/12")
                time.sleep(5)

    if esperar:
        limite = time.time() + timeout
        pendientes = [n for c, (n, _) in INDICES_VECTORIALES.items() if n not in estados]
        while pendientes and time.time() < limite:
            for coleccion, (nombre, _) in INDICES_VECTORIALES.items():
                if nombre not in pendientes:
                    continue
                idx = _buscar_indice_vectorial(db[coleccion], nombre) or {}
                estado = idx.get("status", "DESCONOCIDO")
                if estado == "READY" or idx.get("queryable"):
                    estados[nombre] = "READY"
                    pendientes.remove(nombre)
                    log(f"  🟢 {nombre}: READY")
            if pendientes:
                time.sleep(5)
        for nombre in pendientes:
            estados[nombre] = "PENDIENTE (revisar más tarde)"
    return estados


# --- resumen ---------------------------------------------------------------
@dataclass
class Resumen:
    colecciones: dict[str, dict] = field(default_factory=dict)
    vectoriales: dict[str, str] = field(default_factory=dict)
    antiguas: list[str] = field(default_factory=list)

    def imprimir(self) -> None:
        log("\n" + "=" * 64)
        log("RESUMEN DE LA BASE DE DATOS")
        log("=" * 64)
        if self.antiguas:
            log(f"\n⚠️  Colecciones antiguas todavía presentes: {', '.join(self.antiguas)}")
            log("   Para borrarlas: python scripts/init_db.py --limpiar-antiguas")
        for nombre, info in self.colecciones.items():
            log(f"\n📦 {nombre}  (validación: {info['validacion']}, docs: {info['docs']})")
            for idx in info["indices"]:
                log(f"     - {idx}")
        log("\n🔎 Índices vectoriales:")
        for nombre, estado in self.vectoriales.items():
            log(f"     - {nombre}: {estado}")


def resumen(db: Database) -> Resumen:
    r = Resumen()
    opciones = {c["name"]: c.get("options", {}) for c in db.list_collections()}
    for nombre in SCHEMAS:
        op = opciones.get(nombre, {})
        r.colecciones[nombre] = {
            "validacion": f"{op.get('validationLevel', '-')}/{op.get('validationAction', '-')}"
            if "validator" in op else "SIN VALIDADOR",
            "docs": db[nombre].estimated_document_count(),
            "indices": [i["name"] for i in db[nombre].list_indexes()],
        }
    r.antiguas = antiguas_presentes(db)
    for coleccion, (nombre, _) in INDICES_VECTORIALES.items():
        try:
            idx = _buscar_indice_vectorial(db[coleccion], nombre)
            r.vectoriales[nombre] = idx.get("status", "?") if idx else "NO EXISTE"
        except OperationFailure as e:
            r.vectoriales[nombre] = f"no disponible ({e.code})"
    return r


def inicializar(db: Database, reset: bool = False, vectoriales: bool = True,
                esperar_vectoriales: bool = True, borrar_antiguas: bool = False) -> Resumen:
    if borrar_antiguas:
        log("\n🧹 Colecciones antiguas (Entrega 1)")
        borrar_colecciones_antiguas(db)
    log("\n📦 Colecciones y validadores")
    crear_colecciones(db, reset=reset)
    log("\n📇 Índices")
    crear_indices(db)
    if vectoriales:
        log("\n🔎 Índices vectoriales (Atlas Vector Search)")
        crear_indices_vectoriales(db, esperar=esperar_vectoriales)
    r = resumen(db)
    r.imprimir()
    return r
