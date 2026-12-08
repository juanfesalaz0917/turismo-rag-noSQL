"""Embeddings de imágenes con CLIP (512 dimensiones).

Se usa clip-ViT-B-32 a través de sentence-transformers (es el CLIP
clip-vit-base-patch32 de OpenAI). Un mismo modelo codifica imágenes y textos en
el mismo espacio, lo que permite buscar imagen->imagen y texto->imagen con el
índice `idx_vector_imagenes`. Se puede cambiar con la variable CLIP_MODEL, pero
debe producir 512 dimensiones.

`preparar_imagenes` toma `data/imagenes_meta.json` (metadatos sin vector) y
devuelve los registros completos, listos para la colección `imagenes`.
"""
from __future__ import annotations

import threading

from functools import lru_cache
from pathlib import Path

from . import config
from .schemas import DIM_IMAGEN

MODELO_CLIP_POR_DEFECTO = "clip-ViT-B-32"
# Campos que solo sirven para construir y documentar el dataset; no van a MongoDB.
CAMPOS_AUXILIARES = ("url_descarga",)


class EmbebedorCLIP:
    def __init__(self, nombre: str | None = None):
        self.nombre = nombre or config.obtener("CLIP_MODEL", MODELO_CLIP_POR_DEFECTO)
        self._modelo = None
        self._candado = threading.Lock()

    @property
    def nombre_corto(self) -> str:
        """Es lo que se guarda en `imagenes.modelo`."""
        return self.nombre.split("/")[-1]

    @property
    def modelo(self):
        if self._modelo is None:
            with self._candado:
                if self._modelo is None:
                    from sentence_transformers import SentenceTransformer

                    modelo = SentenceTransformer(self.nombre)
                    dim = modelo.get_sentence_embedding_dimension()
                    if dim != DIM_IMAGEN:
                        raise ValueError(
                            f"El modelo {self.nombre} produce {dim} dimensiones; "
                            f"el esquema y el índice vectorial exigen {DIM_IMAGEN}."
                        )
                    self._modelo = modelo
        return self._modelo

    def codificar_imagenes(self, rutas, lote: int = 16):
        """Embeddings normalizados (n, 512) de archivos de imagen."""
        from PIL import Image

        vectores = []
        rutas = list(rutas)
        for i in range(0, len(rutas), lote):
            imgs = []
            for r in rutas[i:i + lote]:
                with Image.open(r) as f:
                    imgs.append(f.convert("RGB"))
            vectores.append(self.modelo.encode(
                imgs, batch_size=lote, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False))
        import numpy as np

        return np.vstack(vectores) if vectores else np.zeros((0, DIM_IMAGEN))

    def codificar_textos(self, textos, lote: int = 64):
        """Embeddings normalizados (n, 512) de textos (CLIP admite ~77 tokens)."""
        return self.modelo.encode(
            list(textos), batch_size=lote, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False)


def preparar_imagenes(meta: list[dict], raiz: str | Path, embebedor) -> tuple[list[dict], list[str]]:
    """Agrega `embedding` y `modelo` a cada registro. Devuelve (registros, faltantes):
    las imágenes cuyo archivo no está en disco o no se puede abrir se omiten y se
    reportan, porque el esquema exige el vector."""
    raiz = Path(raiz)
    presentes, rutas, faltantes = [], [], []
    for reg in meta:
        ruta = raiz / reg["ruta_archivo"]
        if ruta.is_file():
            presentes.append(reg)
            rutas.append(ruta)
        else:
            faltantes.append(f"{reg['ruta_archivo']}: no existe el archivo")
    if not presentes:
        return [], faltantes

    try:
        vectores = embebedor.codificar_imagenes(rutas)
    except ImportError:  # falta una librería (p. ej. pillow): no es culpa de las imágenes
        raise
    except Exception:  # alguna imagen corrupta: se prueba una por una
        vectores = []
        validos = []
        for reg, ruta in zip(presentes, rutas):
            try:
                vectores.append(embebedor.codificar_imagenes([ruta])[0])
                validos.append(reg)
            except Exception as e:
                faltantes.append(f"{reg['ruta_archivo']}: {e}")
        presentes = validos

    resultado = []
    for reg, v in zip(presentes, vectores):
        completo = {k: val for k, val in reg.items() if k not in CAMPOS_AUXILIARES}
        completo["embedding"] = [float(x) for x in v]
        completo["modelo"] = embebedor.nombre_corto
        resultado.append(completo)
    return resultado, faltantes


@lru_cache(maxsize=1)
def clip_global() -> EmbebedorCLIP:
    """Instancia compartida (la usa la API para no cargar CLIP en cada petición)."""
    return EmbebedorCLIP()
