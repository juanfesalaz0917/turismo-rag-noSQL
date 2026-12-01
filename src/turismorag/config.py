"""Configuración de la conexión a MongoDB.

Las credenciales NUNCA se escriben en el código. Se leen, en este orden, de:
  1. Variables de entorno (las pone Docker Compose o un archivo .env).
  2. Google Colab Secrets (solo si el notebook corre en Colab).

Hay dos modos, controlados por MONGO_MODO:
  - "local": MongoDB Atlas Local en Docker (servicio `mongodb` del compose).
  - "atlas": cluster en la nube (Atlas M0), con MONGO_URI o con
             MONGO_USER + MONGO_PASSWORD + MONGO_CLUSTER.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import quote_plus

RAIZ_REPO = Path(__file__).resolve().parents[2]

try:  # python-dotenv es opcional: en Docker las variables ya vienen del compose
    from dotenv import load_dotenv

    load_dotenv(RAIZ_REPO / ".env", override=False)
except ImportError:  # pragma: no cover
    pass


def _secreto_colab(nombre: str) -> str | None:
    """Lee un secreto de Colab; devuelve None fuera de Colab o si no existe."""
    try:
        from google.colab import userdata  # type: ignore

        return userdata.get(nombre)
    except Exception:
        return None


def obtener(nombre: str, por_defecto: str | None = None) -> str | None:
    """Devuelve el valor sin espacios sobrantes; vacío equivale a no definido."""
    valor = (os.environ.get(nombre) or "").strip()
    if valor:
        return valor
    valor = (_secreto_colab(nombre) or "").strip()
    return valor if valor else por_defecto


def modo() -> str:
    m = (obtener("MONGO_MODO", "local") or "local").strip().lower()
    if m not in {"local", "atlas"}:
        raise ValueError(f"MONGO_MODO debe ser 'local' o 'atlas', no '{m}'")
    return m


def uri_mongo() -> str:
    """Construye la cadena de conexión según el modo."""
    if modo() == "local":
        usuario = obtener("MONGO_LOCAL_USER", "admin")
        clave = obtener("MONGO_LOCAL_PASSWORD", "admin123")
        host = obtener("MONGO_HOST", "localhost")
        puerto = obtener("MONGO_PORT", "27017")
        return (
            f"mongodb://{quote_plus(usuario)}:{quote_plus(clave)}@{host}:{puerto}/"
            "?directConnection=true&authSource=admin"
        )

    uri = obtener("MONGO_URI")
    if uri:
        return uri
    usuario = obtener("MONGO_USER")
    clave = obtener("MONGO_PASSWORD")
    cluster = obtener("MONGO_CLUSTER")
    if not (usuario and clave and cluster):
        raise RuntimeError(
            "Modo 'atlas' sin credenciales: define MONGO_URI o "
            "MONGO_USER, MONGO_PASSWORD y MONGO_CLUSTER (en .env o Colab Secrets)."
        )
    if any(s in cluster for s in ("/", "@", "<", ">", "://")):
        # Error típico: pegar la URI completa en MONGO_CLUSTER. El mensaje no
        # muestra el valor, para no exponer nada sensible en pantalla.
        raise RuntimeError(
            "MONGO_CLUSTER debe contener solo el host, por ejemplo "
            "turismorag.xxxxx.mongodb.net: sin 'mongodb+srv://', sin usuario, "
            "sin contraseña, sin '/' final y sin '<' ni '>'."
        )
    return (
        f"mongodb+srv://{quote_plus(usuario)}:{quote_plus(clave)}@{cluster}/"
        "?retryWrites=true&w=majority&appName=TurismoRAG"
    )


def nombre_bd() -> str:
    return obtener("MONGO_DB", "TurismoRAG") or "TurismoRAG"


def uri_sin_clave(uri: str) -> str:
    """Oculta usuario y contraseña para poder imprimir la URI sin riesgo."""
    return re.sub(r"//[^@/]+@", "//***:***@", uri)
