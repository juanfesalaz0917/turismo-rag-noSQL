"""Estrategias de chunking: fixed-size y sentence-aware.

Las dos reciben el texto completo de un documento y devuelven una lista de
`Chunk`. Todas respetan el tope de 256 tokens del modelo de embeddings (el
validador de `chunks` rechaza `num_tokens` > 256).

Un "token" aquí es un token del tokenizador del modelo (WordPiece en
all-MiniLM-L6-v2), no una palabra. Así `num_tokens` coincide con lo que el
modelo realmente ve. Para las pruebas sin descargar el modelo existe
`TokenizadorRegex`, una aproximación sin dependencias.

Parámetros por defecto (sección 5.2 del enunciado):
  - fixed-size:     256 tokens, solapamiento de 32.
  - sentence-aware: máximo 5 oraciones, solapamiento de 1 oración.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

MAX_TOKENS_CHUNK = 256  # igual al máximo del validador de `chunks`

PARAMETROS_POR_DEFECTO: dict[str, dict] = {
    "fixed-size": {"tamano_tokens": 256, "solape_tokens": 32},
    "sentence-aware": {"max_oraciones": 5, "overlap_oraciones": 1, "max_tokens": 250},
}


# --- tokenizadores --------------------------------------------------------
class Tokenizador(Protocol):
    def offsets(self, texto: str) -> list[tuple[int, int]]:
        """Posición (inicio, fin) en `texto` de cada token, sin tokens especiales."""


class TokenizadorRegex:
    """Aproximación sin dependencias: palabras y signos de puntuación."""

    _RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def offsets(self, texto: str) -> list[tuple[int, int]]:
        return [m.span() for m in self._RE.finditer(texto)]


class TokenizadorHF:
    """Envuelve el tokenizador rápido de Hugging Face del modelo de embeddings."""

    def __init__(self, tokenizador):
        self._tok = tokenizador

    def offsets(self, texto: str) -> list[tuple[int, int]]:
        if not texto.strip():
            return []
        enc = self._tok(
            texto,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )
        return [(int(a), int(b)) for a, b in enc["offset_mapping"]]


# --- resultado ------------------------------------------------------------
@dataclass
class Chunk:
    indice: int
    texto: str
    num_tokens: int
    parametros: dict = field(default_factory=dict)


# --- división en oraciones ------------------------------------------------
_ABREVIATURAS = {
    "sr", "sra", "srta", "dr", "dra", "ud", "uds", "av", "avda", "no", "núm",
    "etc", "pág", "pp", "vs", "prof", "cra", "cll", "cl", "kr", "tel", "dpto",
    "depto", "ej", "mr", "mrs", "ms", "st", "jr", "inc", "ltd",
}
_CORTE = re.compile(
    r"(?P<punto>[.!?…]+[\"”»')\]]*)(?P<esp>\s+)(?=[\"“«¿¡(\[]*[A-ZÁÉÍÓÚÜÑ0-9])"
    r"|(?P<parrafo>\n\s*\n)"
)


def _termina_en_abreviatura(fragmento: str) -> bool:
    m = re.search(r"(\w+)\.$", fragmento)
    if not m:
        return False
    palabra = m.group(1)
    return palabra.lower() in _ABREVIATURAS or (len(palabra) == 1 and palabra.isupper())


def dividir_oraciones(texto: str) -> list[tuple[int, int]]:
    """Devuelve las posiciones (inicio, fin) de cada oración del texto.

    Corta en . ! ? … seguidos de espacio y mayúscula (o dígito), y en los saltos
    de párrafo. No corta tras abreviaturas comunes ("Dr.", "Av.", "etc.") ni tras
    iniciales sueltas ("J. Botero").
    """
    piezas: list[list] = []  # [inicio, fin, corte_fuerte]
    inicio = 0
    for m in _CORTE.finditer(texto):
        if m.group("parrafo"):
            piezas.append([inicio, m.start(), True])
            inicio = m.end()
        else:
            piezas.append([inicio, m.end("punto"), False])
            inicio = m.end("esp")
    piezas.append([inicio, len(texto), True])

    fusionadas: list[list] = []
    for pieza in piezas:
        if (
            fusionadas
            and not fusionadas[-1][2]
            and _termina_en_abreviatura(texto[fusionadas[-1][0]:fusionadas[-1][1]])
        ):
            fusionadas[-1][1] = pieza[1]
            fusionadas[-1][2] = pieza[2]
        else:
            fusionadas.append(pieza)

    oraciones = []
    for a, b, _ in fusionadas:
        fragmento = texto[a:b]
        a += len(fragmento) - len(fragmento.lstrip())
        b -= len(fragmento) - len(fragmento.rstrip())
        if b > a:
            oraciones.append((a, b))
    return oraciones


def _unidades(texto: str, tok: Tokenizador, max_tokens: int) -> list[tuple[int, int, int]]:
    """Oraciones como (inicio, fin, num_tokens). Una oración de más de
    `max_tokens` tokens se parte en ventanas para que ninguna unidad se pase."""
    unidades = []
    for a, b in dividir_oraciones(texto):
        offs = tok.offsets(texto[a:b])
        if not offs:
            continue
        if len(offs) <= max_tokens:
            unidades.append((a, b, len(offs)))
            continue
        for k in range(0, len(offs), max_tokens):
            trozo = offs[k:k + max_tokens]
            unidades.append((a + trozo[0][0], a + trozo[-1][1], len(trozo)))
    return unidades


# --- estrategias ----------------------------------------------------------
def chunk_fixed_size(
    texto: str, tok: Tokenizador, tamano_tokens: int = 256, solape_tokens: int = 32
) -> list[Chunk]:
    """Ventanas de `tamano_tokens` tokens que avanzan de a (tamano - solape)."""
    if not 0 <= solape_tokens < tamano_tokens <= MAX_TOKENS_CHUNK:
        raise ValueError("Se exige 0 <= solape < tamano <= 256")
    offs = tok.offsets(texto)
    if not offs:
        return []
    params = {"tamano_tokens": tamano_tokens, "solape_tokens": solape_tokens}
    paso = tamano_tokens - solape_tokens
    chunks: list[Chunk] = []
    ini = 0
    while True:
        fin = min(ini + tamano_tokens, len(offs))
        chunks.append(
            Chunk(len(chunks), texto[offs[ini][0]:offs[fin - 1][1]], fin - ini, dict(params))
        )
        if fin == len(offs):
            return chunks
        ini += paso


def chunk_sentence_aware(
    texto: str,
    tok: Tokenizador,
    max_oraciones: int = 5,
    overlap_oraciones: int = 1,
    max_tokens: int = 250,
) -> list[Chunk]:
    """Agrupa hasta `max_oraciones` oraciones completas sin pasar de `max_tokens`.
    Cada chunk repite las últimas `overlap_oraciones` oraciones del anterior."""
    if max_oraciones < 1 or not 0 <= overlap_oraciones < max_oraciones:
        raise ValueError("Se exige max_oraciones >= 1 y 0 <= overlap < max_oraciones")
    if not 1 <= max_tokens <= MAX_TOKENS_CHUNK:
        raise ValueError("max_tokens debe estar entre 1 y 256")
    unidades = _unidades(texto, tok, max_tokens)
    params = {
        "max_oraciones": max_oraciones,
        "overlap_oraciones": overlap_oraciones,
        "max_tokens": max_tokens,
    }
    chunks: list[Chunk] = []
    n, i = len(unidades), 0
    while i < n:
        j, total = i, 0
        while j < n and (j - i) < max_oraciones and (j == i or total + unidades[j][2] <= max_tokens):
            total += unidades[j][2]
            j += 1
        chunks.append(
            Chunk(len(chunks), texto[unidades[i][0]:unidades[j - 1][1]], total, dict(params))
        )
        if j >= n:
            break
        i = max(j - overlap_oraciones, i + 1)
    return chunks


def chunkear(
    estrategia: str,
    texto: str,
    tok: Tokenizador,
    **parametros,
) -> list[Chunk]:
    """Despacha a la estrategia pedida. `parametros` pisa los valores por defecto."""
    if estrategia not in PARAMETROS_POR_DEFECTO:
        raise ValueError(f"Estrategia desconocida: {estrategia!r}")
    p = {**PARAMETROS_POR_DEFECTO[estrategia], **parametros}
    if estrategia == "fixed-size":
        return chunk_fixed_size(texto, tok, **p)
    return chunk_sentence_aware(texto, tok, **p)
