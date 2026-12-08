"""Modelo de embeddings de texto (sentence-transformers).

Por defecto all-MiniLM-L6-v2 (384 dimensiones), como pide el enunciado. Se
puede cambiar con la variable EMBEDDING_MODEL, por ejemplo a
paraphrase-multilingual-MiniLM-L12-v2 (también de 384 dimensiones, mejor en
español). Un modelo con otra dimensión no sirve: el validador de `chunks` y el
índice vectorial exigen exactamente 384.

El modelo se carga la primera vez que se usa (la descarga tarda y pesa ~90 MB).
"""
from __future__ import annotations

import threading

from functools import lru_cache

from . import config
from .chunking import MAX_TOKENS_CHUNK, TokenizadorHF
from .schemas import DIM_TEXTO

MODELO_POR_DEFECTO = "all-MiniLM-L6-v2"


class Embebedor:
    def __init__(self, nombre: str | None = None):
        self.nombre = nombre or config.obtener("EMBEDDING_MODEL", MODELO_POR_DEFECTO)
        self._modelo = None
        self._candado = threading.Lock()

    @property
    def nombre_corto(self) -> str:
        """Nombre sin el prefijo del repositorio; es lo que se guarda en `chunks.modelo`."""
        return self.nombre.split("/")[-1]

    @property
    def modelo(self):
        if self._modelo is None:
            with self._candado:
                if self._modelo is None:
                    from sentence_transformers import SentenceTransformer

                    modelo = SentenceTransformer(self.nombre)
                    dim = modelo.get_sentence_embedding_dimension()
                    if dim != DIM_TEXTO:
                        raise ValueError(
                            f"El modelo {self.nombre} produce {dim} dimensiones; "
                            f"el esquema y el índice vectorial exigen {DIM_TEXTO}."
                        )
                    # Un chunk de 256 tokens más [CLS] y [SEP] no debe truncarse.
                    modelo.max_seq_length = max(modelo.max_seq_length, MAX_TOKENS_CHUNK + 2)
                    self._modelo = modelo
        return self._modelo

    def tokenizador(self) -> TokenizadorHF:
        return TokenizadorHF(self.modelo.tokenizer)

    def codificar(self, textos, lote: int = 64):
        """Embeddings normalizados (norma 1), como arreglo de numpy (n, 384).
        Con vectores normalizados, el producto punto es la similitud coseno."""
        return self.modelo.encode(
            list(textos),
            batch_size=lote,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )


@lru_cache(maxsize=1)
def embebedor_global() -> Embebedor:
    """Instancia compartida (la usa la API para no cargar el modelo en cada petición)."""
    return Embebedor()
