"""
BERT (Sentence-Transformers, MiniLM multilingüe). Se carga una sola vez y de forma perezosa.
Si la biblioteca no está instalada o USAR_BERT=0, todo el sistema sigue funcionando con TF-IDF.
"""
import logging

import numpy as np

import config

log = logging.getLogger(__name__)
_modelo = None
_intentado = False


def disponible() -> bool:
    return obtener_modelo() is not None


def obtener_modelo():
    global _modelo, _intentado
    if _intentado:
        return _modelo
    _intentado = True
    if not config.USAR_BERT:
        return None
    try:
        from sentence_transformers import SentenceTransformer

        _modelo = SentenceTransformer(config.MODELO_BERT)
        log.info("BERT cargado: %s", config.MODELO_BERT)
    except Exception as e:  # sin internet, sin torch, etc.
        log.warning("BERT no disponible (%s). Se usará solo TF-IDF.", e)
        _modelo = None
    return _modelo


def codificar(textos: list[str]) -> np.ndarray | None:
    modelo = obtener_modelo()
    if modelo is None or not textos:
        return None
    return modelo.encode(textos, normalize_embeddings=True, show_progress_bar=False)


def coseno(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n,d), b: (m,d) normalizados -> (n,m)."""
    return a @ b.T
