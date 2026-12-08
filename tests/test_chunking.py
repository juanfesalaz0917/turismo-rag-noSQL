"""Pruebas de las estrategias de chunking (sin MongoDB ni modelo de embeddings)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from turismorag.chunking import (  # noqa: E402
    MAX_TOKENS_CHUNK,
    TokenizadorRegex,
    chunk_fixed_size,
    chunk_semantic,
    chunk_sentence_aware,
    chunkear,
    dividir_oraciones,
)

TOK = TokenizadorRegex()


def oraciones(texto):
    return [texto[a:b] for a, b in dividir_oraciones(texto)]


def texto_de_n_oraciones(n, palabras=8):
    return " ".join(f"Esta es la oración número {i} " + "con palabras " * (palabras // 2) + "."
                    for i in range(n)).replace(" .", ".")


# --- oraciones ------------------------------------------------------------
def test_divide_en_oraciones_simples():
    assert oraciones("Hola mundo. ¿Cómo estás? ¡Muy bien! Gracias.") == [
        "Hola mundo.", "¿Cómo estás?", "¡Muy bien!", "Gracias.",
    ]


def test_no_corta_tras_abreviaturas_ni_iniciales():
    t = "El Dr. Gómez visitó la Av. Colombia con J. Botero. Luego regresó."
    assert oraciones(t) == [
        "El Dr. Gómez visitó la Av. Colombia con J. Botero.", "Luego regresó.",
    ]


def test_no_corta_en_decimales_ni_minusculas():
    t = "La tasa fue de 3.5 por ciento en el año. se mantuvo estable."
    assert oraciones(t) == [t]


def test_corta_en_saltos_de_parrafo():
    assert oraciones("Primer párrafo sin punto\n\nSegundo párrafo.") == [
        "Primer párrafo sin punto", "Segundo párrafo.",
    ]


# --- fixed-size -----------------------------------------------------------
def test_fixed_size_respeta_tamano_y_solape():
    texto = " ".join(f"p{i}" for i in range(600))
    chunks = chunk_fixed_size(texto, TOK, tamano_tokens=256, solape_tokens=32)
    assert [c.num_tokens for c in chunks] == [256, 256, 152]
    assert [c.indice for c in chunks] == [0, 1, 2]
    # los últimos 32 tokens de un chunk son los primeros 32 del siguiente
    assert chunks[0].texto.split()[-32:] == chunks[1].texto.split()[:32]
    # recorre todo el texto
    assert chunks[0].texto.startswith("p0") and chunks[-1].texto.endswith("p599")


def test_fixed_size_texto_corto_da_un_chunk():
    chunks = chunk_fixed_size("Un texto breve.", TOK)
    assert len(chunks) == 1 and chunks[0].texto == "Un texto breve."


def test_fixed_size_texto_vacio():
    assert chunk_fixed_size("   ", TOK) == []


def test_fixed_size_parametros_invalidos():
    with pytest.raises(ValueError):
        chunk_fixed_size("x", TOK, tamano_tokens=32, solape_tokens=32)
    with pytest.raises(ValueError):
        chunk_fixed_size("x", TOK, tamano_tokens=300, solape_tokens=0)


# --- sentence-aware -------------------------------------------------------
def test_sentence_aware_maximo_5_oraciones_y_overlap_de_1():
    texto = " ".join(f"Oración {i} del texto." for i in range(12))
    chunks = chunk_sentence_aware(texto, TOK, max_oraciones=5, overlap_oraciones=1)
    por_chunk = [oraciones(c.texto) for c in chunks]
    assert all(len(o) <= 5 for o in por_chunk)
    assert por_chunk[0][-1] == por_chunk[1][0]          # overlap de 1 oración
    assert por_chunk[0][0] == "Oración 0 del texto."
    assert por_chunk[-1][-1] == "Oración 11 del texto."  # cubre todo el texto


def test_sentence_aware_no_corta_oraciones():
    texto = texto_de_n_oraciones(9)
    for c in chunk_sentence_aware(texto, TOK):
        assert c.texto.endswith(".") and c.texto[0].isupper()


def test_sentence_aware_respeta_tope_de_tokens():
    texto = " ".join(f"Oración con unas cuantas palabras de relleno número {i}." for i in range(30))
    chunks = chunk_sentence_aware(texto, TOK, max_oraciones=5, max_tokens=40)
    assert all(c.num_tokens <= 40 for c in chunks)


def test_sentence_aware_parte_una_oracion_gigante():
    texto = "palabra " * 600 + "fin."
    chunks = chunk_sentence_aware(texto, TOK, max_tokens=250)
    assert len(chunks) >= 3
    assert all(c.num_tokens <= 250 for c in chunks)


def test_sentence_aware_parametros_invalidos():
    with pytest.raises(ValueError):
        chunk_sentence_aware("x", TOK, max_oraciones=2, overlap_oraciones=2)


# --- semantic -------------------------------------------------------------
def embeber_por_tema(frases):
    """Vectores falsos: el tema (café, metro u otro) define la dirección."""
    temas = {"café": 0, "metro": 1}
    vecs = np.zeros((len(frases), 8))
    for i, f in enumerate(frases):
        vecs[i, next((v for k, v in temas.items() if k in f.lower()), 2)] = 1.0
    return vecs


def test_semantic_separa_por_cambio_de_tema():
    texto = (
        "El café crece en la montaña. El café se cosecha a mano. "
        "El metro cruza la ciudad. El metro llega a la estación. "
        "Hay un parque grande."
    )
    chunks = chunk_semantic(texto, TOK, embeber_por_tema, umbral_similitud=0.8, min_tokens=0)
    assert [oraciones(c.texto) for c in chunks] == [
        ["El café crece en la montaña.", "El café se cosecha a mano."],
        ["El metro cruza la ciudad.", "El metro llega a la estación."],
        ["Hay un parque grande."],
    ]


def test_semantic_un_solo_tema_da_un_chunk():
    texto = "El café es bueno. El café es rico. El café es colombiano."
    assert len(chunk_semantic(texto, TOK, embeber_por_tema)) == 1


def test_semantic_respeta_tope_de_tokens():
    texto = " ".join(f"El café número {i} es muy rico." for i in range(40))
    chunks = chunk_semantic(texto, TOK, embeber_por_tema, max_tokens=50)
    assert len(chunks) > 1 and all(c.num_tokens <= 50 for c in chunks)


def test_semantic_sin_minimo_degenera_en_oraciones_sueltas_y_con_minimo_no():
    # cada oración trata un tema distinto: la similitud nunca llega al umbral
    def distinta(frases):
        return np.eye(len(frases), 16)[: len(frases)]

    texto = " ".join(f"Oración número {i} sobre algo distinto." for i in range(12))
    sin_minimo = chunk_semantic(texto, TOK, distinta, min_tokens=0)
    con_minimo = chunk_semantic(texto, TOK, distinta, min_tokens=20)
    assert len(sin_minimo) == 12
    assert len(con_minimo) < len(sin_minimo)
    assert all(c.num_tokens >= 20 for c in con_minimo[:-1])


def test_semantic_une_la_cola_pequena_al_chunk_anterior():
    def distinta(frases):
        return np.eye(len(frases), 16)[: len(frases)]

    texto = " ".join(f"Oración número {i} sobre algo distinto." for i in range(5))
    chunks = chunk_semantic(texto, TOK, distinta, min_tokens=20)
    assert all(c.num_tokens >= 20 for c in chunks)


def test_semantic_minimo_mayor_que_el_tope_no_falla():
    texto = " ".join(f"El café número {i} es muy rico." for i in range(20))
    chunks = chunk_semantic(texto, TOK, embeber_por_tema, max_tokens=50, min_tokens=100)
    assert chunks and all(c.num_tokens <= 50 for c in chunks)


# --- despachador ----------------------------------------------------------
def test_chunkear_usa_los_parametros_por_defecto_del_enunciado():
    texto = " ".join(f"p{i}" for i in range(300))
    c = chunkear("fixed-size", texto, TOK)
    assert c[0].parametros == {"tamano_tokens": 256, "solape_tokens": 32}


def test_chunkear_semantic_exige_embeber():
    with pytest.raises(ValueError):
        chunkear("semantic", "Hola. Adiós.", TOK)


def test_chunkear_rechaza_estrategia_inventada():
    with pytest.raises(ValueError):
        chunkear("aleatoria", "texto", TOK)


def test_ningun_chunk_pasa_del_maximo_del_esquema():
    texto = texto_de_n_oraciones(80, palabras=30)
    for est in ("fixed-size", "sentence-aware", "semantic"):
        for c in chunkear(est, texto, TOK, embeber=embeber_por_tema):
            assert 1 <= c.num_tokens <= MAX_TOKENS_CHUNK, est
