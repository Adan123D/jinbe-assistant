"""
Índice compartido por los modos A y B.

USO OBLIGATORIO DE TF-IDF (requisito 1.5): TfidfVectorizer de scikit-learn sobre los fragmentos.
  - Modo A: localizar los fragmentos más parecidos a la pregunta.
  - Modo B: términos clave de un documento/subtema y selección de oraciones.
Además guarda los embeddings BERT de cada oración (si BERT está disponible).
"""
import logging
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from corpus.loader import Documento, cargar_documentos
from corpus.segmentador import Fragmento, segmentar
from nlp import embeddings
from nlp.texto import raiz, terminos

log = logging.getLogger(__name__)


def analizador(texto: str) -> list[str]:
    """Unigramas + bigramas de términos normalizados (tokenización propia con regex)."""
    t = terminos(texto)
    return t + [f"{a} {b}" for a, b in zip(t, t[1:])]


@dataclass
class Oracion:
    texto: str
    frag_id: int
    pos: int  # posición dentro del fragmento


class IndiceCorpus:
    def __init__(self, docs: list[Documento]):
        self.docs = docs
        self.fragmentos: list[Fragmento] = segmentar(docs) if docs else []
        self.oraciones: list[Oracion] = [
            Oracion(o, f.id, i) for f in self.fragmentos for i, o in enumerate(f.oraciones)
        ]
        self.vocabulario: set[str] = set()
        self.prefijos: set[str] = set()
        self.palabras: set[str] = set()
        self.formas: dict[str, str] = {}
        self.tfidf = None
        self.m_frag = None
        self.m_orac = None
        self.emb_orac = None
        self.emb_frag = None
        if self.fragmentos:
            self._construir()

    def _construir(self) -> None:
        self.tfidf = TfidfVectorizer(analyzer=analizador, sublinear_tf=True, min_df=1)
        self.m_frag = self.tfidf.fit_transform([f.texto for f in self.fragmentos])
        self.m_orac = self.tfidf.transform([o.texto for o in self.oraciones])
        self.vocabulario = {t for f in self.fragmentos for t in terminos(f.texto)}
        # prefijos de 5 letras de las palabras del corpus (para reconocer variantes: pesa ~ pesar)
        self.palabras = {t for f in self.fragmentos for t in terminos(f.texto, raices=False)}
        self.prefijos = {t[:5] for t in self.palabras if len(t) >= 5}
        self.formas = self._formas_escritas()
        self.emb_orac = embeddings.codificar([o.texto for o in self.oraciones])
        self.emb_frag = embeddings.codificar([f.texto for f in self.fragmentos])
        log.info("Índice: %d docs, %d fragmentos, %d oraciones, BERT=%s",
                 len(self.docs), len(self.fragmentos), len(self.oraciones), self.emb_orac is not None)

    # ------------------------------------------------------------------ utilidades
    @property
    def vacio(self) -> bool:
        return not self.fragmentos

    def sim_fragmentos(self, consulta: str) -> np.ndarray:
        return cosine_similarity(self.tfidf.transform([consulta]), self.m_frag)[0]

    def sim_oraciones(self, consulta: str, ids: list[int] | None = None) -> np.ndarray:
        m = self.m_orac if ids is None else self.m_orac[ids]
        return cosine_similarity(self.tfidf.transform([consulta]), m)[0]

    def terminos_clave(self, frag_ids: list[int], n: int = 8) -> list[tuple[str, float]]:
        """Términos con mayor peso TF-IDF promedio en los fragmentos indicados."""
        sub = self.m_frag[frag_ids].mean(axis=0).A1
        nombres = self.tfidf.get_feature_names_out()
        orden = np.argsort(sub)[::-1]
        salida, vistos = [], set()
        for j in orden:
            termino = nombres[j]
            if sub[j] <= 0 or len(salida) >= n:
                break
            partes = termino.split()
            if any(p in vistos for p in partes) and len(partes) == 1:
                continue
            vistos.update(partes)
            salida.append((self._legible(termino, frag_ids), round(float(sub[j]), 4)))
        return salida

    def _legible(self, termino: str, frag_ids: list[int]) -> str:
        """Recupera la forma original (con acentos) de una raíz para mostrarla en pantalla."""
        from nlp.regex_utils import tokenizar
        from nlp.texto import normalizar, raiz

        partes = termino.split()
        formas = []
        for p in partes:
            forma = p
            for fid in frag_ids:
                for tok in tokenizar(self.fragmentos[fid].texto):
                    if raiz(normalizar(tok)) == p:
                        forma = tok.lower()
                        break
                if forma != p:
                    break
            formas.append(forma)
        return " ".join(formas)

    def _formas_escritas(self) -> dict[str, str]:
        """Forma normalizada -> forma escrita más frecuente en el corpus («mexico» -> «México»,
        «crias» -> «crías»). Las oraciones que inician con mayúscula no cuentan para el uso de mayúsculas."""
        from collections import Counter

        from nlp.regex_utils import tokenizar
        from nlp.texto import normalizar

        conteo: dict[str, Counter] = {}
        for o in self.oraciones:
            for i, tok in enumerate(tokenizar(o.texto)):
                forma = tok.lower() if i == 0 else tok
                conteo.setdefault(normalizar(tok), Counter())[forma] += 1
        return {clave: c.most_common(1)[0][0] for clave, c in conteo.items()}

    def restaurar_escritura(self, consulta: str) -> str:
        """Devuelve la consulta con acentos y mayúsculas como aparecen en el corpus:
        «cuantas crias tiene una mantarraya en mexico» -> «cuantas crías tiene una mantarraya en México».
        TF-IDF ya ignora acentos, pero BERT no: sin esto la similitud baja y se pierde la respuesta."""
        import re

        from nlp.texto import normalizar

        def cambiar(m: re.Match) -> str:
            tok = m.group(0)
            if tok != tok.lower():  # el usuario ya escribió mayúsculas: se respeta
                return tok
            return self.formas.get(normalizar(tok), tok)

        return re.sub(r"[^\W\d_]+", cambiar, consulta)

    def cobertura(self, consulta: str) -> float:
        """Proporción de términos de la consulta que existen en el vocabulario del corpus."""
        t = terminos(consulta)
        if not t:
            return 0.0
        return sum(1 for x in t if x in self.vocabulario) / len(t)

    # terminaciones verbales frecuentes en preguntas (de la más larga a la más corta)
    TERMINACIONES = sorted(["aron", "ieron", "aban", "ian", "ado", "ada", "ados", "adas", "ido", "ida", "idos", "idas",
                            "an", "en", "as", "es", "io", "a", "e", "o"], key=len, reverse=True)

    def _es_variante_verbal(self, palabra: str) -> bool:
        """¿Es una forma conjugada de una palabra del corpus? Se quita la terminación y se buscan
        palabras del corpus que empiecen con esa raíz, probando los cambios de raíz del español
        (e→i: mide/medir, o→ue: vuelve/volver, e→ie: tiene/tener)."""
        for t in self.TERMINACIONES:
            if palabra.endswith(t) and len(palabra) - len(t) >= 3:
                base = palabra[: -len(t)]
                variantes = {base, base.replace("i", "e"), base.replace("ue", "o"), base.replace("ie", "e")}
                return any(c.startswith(v) for v in variantes for c in self.palabras)
        return False

    def terminos_desconocidos(self, consulta: str) -> list[str]:
        """Palabras de la consulta que el corpus no contiene ni como variante.
        Ej.: «pesa» (pesar) y «mide» (medir) se reconocen; «tortuga» o «pingüino» son desconocidas."""
        return [p for p in terminos(consulta, raices=False)
                if raiz(p) not in self.vocabulario and p[:5] not in self.prefijos and not self._es_variante_verbal(p)]

    def resumen_estado(self) -> dict:
        return {
            "documentos": [
                {"id": d.id, "archivo": d.archivo, "titulo": d.titulo, "palabras": d.palabras,
                 "procedencia": d.procedencia,
                 "fragmentos": sum(1 for f in self.fragmentos if f.doc_id == d.id)}
                for d in self.docs
            ],
            "fragmentos": len(self.fragmentos),
            "oraciones": len(self.oraciones),
            "bert": self.emb_orac is not None,
        }


_indice: IndiceCorpus | None = None


def obtener_indice(recargar: bool = False) -> IndiceCorpus:
    global _indice
    if _indice is None or recargar:
        _indice = IndiceCorpus(cargar_documentos(config.DOCS_DIR))
    return _indice
