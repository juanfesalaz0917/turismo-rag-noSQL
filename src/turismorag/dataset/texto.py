"""Limpieza y selección del texto de los artículos (funciones puras).

Los artículos de Wikipedia llegan como texto plano con los títulos de sección
marcados como "== Historia ==". Se parten por secciones, se descartan las que no
aportan al RAG (referencias, enlaces externos...) y se arma un texto de tamaño
acotado que conserva la introducción y, de preferencia, las secciones más útiles
para turismo.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass

ENCABEZADO = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")

# Secciones sin valor para responder preguntas (en minúscula, sin tildes sobrantes).
EXCLUIDAS = {
    "referencias", "enlaces externos", "véase también", "vease tambien", "notas",
    "bibliografía", "bibliografia", "notas y referencias", "fuentes", "galería", "galeria",
    "referencias y notas", "ver también", "lecturas adicionales", "otros proyectos",
    "references", "external links", "see also", "notes", "further reading", "bibliography",
    "sources", "gallery", "footnotes", "citations", "notes and references",
}

# Secciones que se prefieren cuando el texto no cabe completo.
PRIORIDAD_TURISMO = (
    "turismo", "atractivo", "lugares de interés", "sitios de interés", "qué ver", "ver",
    "hacer", "comer", "gastronom", "cultura", "fiestas", "festiv", "historia", "geograf",
    "clima", "ubicaci", "descripci", "carnaval", "feria", "tourism", "attraction", "sights",
    "see", "do", "eat", "cuisine", "culture", "festival", "history", "geography", "climate",
    "get in", "llegar", "visit", "descripción", "características", "origen", "patrimonio",
)


@dataclass
class Seccion:
    titulo: str | None
    texto: str


def limpiar_extracto(texto: str) -> str:
    """Normaliza espacios y saltos de línea sin tocar el contenido."""
    texto = texto.replace("\r", "").replace("\xa0", " ").replace("​", "")
    texto = re.sub(r"[ \t]+\n", "\n", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def quitar_html(valor: str | None) -> str:
    """Quita etiquetas y entidades HTML (los metadatos de Commons vienen en HTML)."""
    if not valor:
        return ""
    sin_etiquetas = re.sub(r"<[^>]+>", " ", valor)
    return re.sub(r"\s+", " ", html.unescape(sin_etiquetas)).strip()


def partir_secciones(texto: str) -> list[Seccion]:
    """Introducción + secciones, sin las excluidas ni sus subsecciones."""
    secciones: list[Seccion] = [Seccion(None, "")]
    excluyendo_desde: int | None = None  # nivel de la sección excluida en curso
    for linea in limpiar_extracto(texto).split("\n"):
        m = ENCABEZADO.match(linea.strip())
        if m:
            nivel, titulo = len(m.group(1)), m.group(2).strip()
            if excluyendo_desde is not None and nivel > excluyendo_desde:
                continue  # subsección de una sección excluida
            excluyendo_desde = nivel if titulo.lower() in EXCLUIDAS else None
            if excluyendo_desde is None:
                secciones.append(Seccion(titulo, ""))
            continue
        if excluyendo_desde is None:
            secciones[-1].texto += linea + "\n"
    resultado = []
    for s in secciones:
        cuerpo = re.sub(r"\n{3,}", "\n\n", s.texto).strip()
        if cuerpo:
            resultado.append(Seccion(s.titulo, cuerpo))
    return resultado


def _prioridad(titulo: str | None) -> int:
    if titulo is None:
        return 0
    t = titulo.lower()
    return 1 if any(clave in t for clave in PRIORIDAD_TURISMO) else 2


def recortar(texto: str, limite: int) -> tuple[str, bool]:
    """Recorta a `limite` caracteres sin partir párrafos (y, si hace falta, sin
    partir la oración). Devuelve (texto, fue_recortado)."""
    if len(texto) <= limite:
        return texto, False
    parrafos, usado = [], 0
    for p in texto.split("\n\n"):
        if usado + len(p) + (2 if parrafos else 0) > limite:
            break
        parrafos.append(p)
        usado += len(p) + (2 if len(parrafos) > 1 else 0)
    if parrafos:
        return "\n\n".join(parrafos), True
    corte = texto[:limite]
    ultimo = max(corte.rfind(". "), corte.rfind(".\n"))
    if ultimo > limite * 0.4:
        return corte[:ultimo + 1], True
    return corte[:corte.rfind(" ")].rstrip(",;: ") + "…", True


def seleccionar_texto(texto: str, presupuesto: int) -> tuple[str, list[str], bool]:
    """Devuelve (texto final, títulos de las secciones incluidas, hubo recorte).

    La introducción va siempre. Después se agregan secciones por prioridad (las de
    turismo primero) hasta llenar `presupuesto`; el resultado queda en el orden
    original del artículo. Los títulos de sección no se incluyen en el texto.
    """
    secciones = partir_secciones(texto)
    if not secciones:
        return "", [], False
    elegidas: dict[int, str] = {}
    restante, recortado = presupuesto, False
    orden = sorted(range(len(secciones)), key=lambda i: (_prioridad(secciones[i].titulo), i))
    for i in orden:
        cuerpo = secciones[i].texto
        necesita = len(cuerpo) + (2 if elegidas else 0)
        if necesita <= restante:
            elegidas[i] = cuerpo
            restante -= necesita
        elif restante > 600 or not elegidas:
            parte, _ = recortar(cuerpo, max(restante - 2, 200))
            elegidas[i] = parte
            recortado = True
            restante = 0
        else:
            recortado = True
    final = "\n\n".join(elegidas[i] for i in sorted(elegidas))
    titulos = [secciones[i].titulo for i in sorted(elegidas) if secciones[i].titulo]
    return final, titulos, recortado or len(elegidas) < len(secciones)


def primer_parrafo(texto: str, maximo: int = 600) -> str:
    """Primer párrafo, recortado a la última oración completa que quepa."""
    parrafo = texto.strip().split("\n\n")[0].strip()
    if len(parrafo) <= maximo:
        return parrafo
    corte = parrafo[:maximo]
    ultimo = max(corte.rfind(". "), corte.rfind(".”"), corte.rfind('."'))
    return corte[:ultimo + 1] if ultimo > maximo * 0.4 else corte[:corte.rfind(" ")] + "…"
