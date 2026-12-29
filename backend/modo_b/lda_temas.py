"""
LDA para proponer temas y palabras clave (biblioteca permitida: scikit-learn).
La matriz de entrada es la Bolsa de Palabras PROPIA (nlp/bow.py), no CountVectorizer.
Cada fragmento del corpus es un documento para LDA (por eso conviene segmentar).
"""
import numpy as np
from sklearn.decomposition import LatentDirichletAllocation

import config
from nlp.bow import BolsaDePalabras
from nlp.texto import terminos


class ModeloTemas:
    def __init__(self, textos: list[str], n_temas: int | None = None, semilla: int = 42):
        self.tokens = [terminos(t) for t in textos]
        self.bow = BolsaDePalabras(min_df=1, max_df_ratio=0.85)
        matriz = self.bow.ajustar_transformar(self.tokens)  # BoW propia (arreglo numpy)
        n = n_temas or config.LDA_TEMAS
        n = max(2, min(n, len(textos)))
        self.lda = LatentDirichletAllocation(n_components=n, max_iter=100, learning_method="batch",
                                             random_state=semilla, doc_topic_prior=0.3, topic_word_prior=0.1)
        self.dist_docs = self.lda.fit_transform(matriz)  # (n_fragmentos, n_temas)
        self.n_temas = n

    def palabras_tema(self, k: int, n: int = 8) -> list[str]:
        pesos = self.lda.components_[k]
        return [self.bow.terminos[j] for j in np.argsort(pesos)[::-1][:n]]

    def temas(self, n_palabras: int = 8) -> list[dict]:
        return [{"tema": k, "palabras": self.palabras_tema(k, n_palabras)} for k in range(self.n_temas)]

    def temas_dominantes(self, frag_ids: list[int], top: int = 2) -> list[dict]:
        """Temas con mayor peso promedio en los fragmentos seleccionados."""
        if not frag_ids:
            return []
        prom = self.dist_docs[frag_ids].mean(axis=0)
        orden = np.argsort(prom)[::-1][:top]
        return [{"tema": int(k), "peso": round(float(prom[k]), 3), "palabras": self.palabras_tema(int(k))} for k in orden]
