"""
Detección de idioma con Naive Bayes multinomial sobre n-gramas de caracteres.
IMPLEMENTACIÓN PROPIA (Naive Bayes y n-gramas son temas de los parciales): no se usa
scikit-learn, Counter ni métodos auxiliares (append, join, split, strip, get...). Solo
diccionarios, ciclos y funciones escritas aquí. Para los cálculos: math.log y math.exp.
La normalización previa (minúsculas, apóstrofos, puntuación) la hace el módulo de regex
del equipo (nlp/regex_utils.py), porque el uso de regex es obligatorio en la práctica.

Clases: 'en', 'fr' y 'es'. El español se entrena como tercera clase para que la interfaz
(o un alumno que responde en español) NO se confunda con inglés o francés.

Decisión:
  - Si la frase tiene menos de LANGID_MIN_PALABRAS -> ambigua.
  - Si P(ganadora) < LANGID_UMBRAL -> ambigua, se pide otra frase breve.
  - Si la clase ganadora es 'es' -> se pide repetir en inglés o francés.
Las probabilidades se calibran dividiendo la log-verosimilitud entre el número de n-gramas
(promedio por n-grama) y multiplicando por una temperatura: así una frase de 3 palabras no
recibe probabilidades de 0.9999 artificiales.
"""
import json
import math

import config
from nlp.regex_utils import normalizar_transcripcion, tokenizar

NOMBRES = {"en": "inglés", "fr": "francés", "es": "español"}
CLASES = ("en", "fr", "es")
N_MIN, N_MAX = 1, 4


# ---------------------------------------------------------------------------
# Utilidades propias (sustituyen a split, strip y splitlines)
# ---------------------------------------------------------------------------
ESPACIOS = {" ": True, "\t": True, "\n": True, "\r": True}


def palabras(texto: str):
    """Genera las palabras de un texto separadas por espacios, recorriendo carácter por carácter."""
    actual = ""
    for c in texto:
        if c in ESPACIOS:
            if actual != "":
                yield actual
            actual = ""
        else:
            actual = actual + c
    if actual != "":
        yield actual


def recortar(texto: str) -> str:
    """Quita espacios y saltos de línea al inicio y al final."""
    inicio, fin = 0, len(texto)
    while inicio < fin and texto[inicio] in ESPACIOS:
        inicio = inicio + 1
    while fin > inicio and texto[fin - 1] in ESPACIOS:
        fin = fin - 1
    return texto[inicio:fin]


def solo_espacios(texto: str) -> bool:
    for c in texto:
        if c not in ESPACIOS:
            return False
    return True


def contar_ngramas(texto: str) -> tuple[dict, int]:
    """Cuenta los n-gramas de caracteres (n = 1..4) de cada palabra, con un espacio como borde.
    Devuelve (conteos, total). Ej.: 'je' -> ' j', 'je', 'e ', ' je', 'je ', ' je ', 'j', 'e'."""
    conteos = {}
    total = 0
    for palabra in palabras(normalizar_transcripcion(texto)):
        p = " " + palabra + " "
        largo = len(p)
        for n in range(N_MIN, N_MAX + 1):
            for i in range(largo - n + 1):
                g = p[i:i + n]
                if solo_espacios(g):
                    continue
                if g in conteos:
                    conteos[g] = conteos[g] + 1
                else:
                    conteos[g] = 1
                total = total + 1
    return conteos, total


class NaiveBayesIdioma:
    def __init__(self, alfa: float = 0.5, temperatura: float = 12.0):
        self.alfa = alfa                  # suavizado de Laplace / Lidstone
        self.temperatura = temperatura
        self.conteos = {}                 # clase -> {ngrama: frecuencia}
        self.totales = {}                 # clase -> total de n-gramas
        self.frases = {}                  # clase -> número de frases (para el prior)
        self.vocab = {}                   # ngrama -> True
        self.tam_vocab = 0
        self.priors = {}
        for c in CLASES:
            self.conteos[c] = {}
            self.totales[c] = 0
            self.frases[c] = 0

    def entrenar_frase(self, clase: str, texto: str) -> None:
        conteos, total = contar_ngramas(texto)
        tabla = self.conteos[clase]
        for g in conteos:
            if g in tabla:
                tabla[g] = tabla[g] + conteos[g]
            else:
                tabla[g] = conteos[g]
            if g not in self.vocab:
                self.vocab[g] = True
                self.tam_vocab = self.tam_vocab + 1
        self.totales[clase] = self.totales[clase] + total
        self.frases[clase] = self.frases[clase] + 1

    def finalizar(self) -> "NaiveBayesIdioma":
        n_total = 0
        for c in CLASES:
            n_total = n_total + self.frases[c]
        for c in CLASES:
            self.priors[c] = self.frases[c] / n_total
        return self

    def log_verosimilitud(self, texto: str) -> tuple[dict, int]:
        """log P(texto | clase) = Σ conteo(g) · log( (N_c(g) + α) / (N_c + α·V) )"""
        conteos, total = contar_ngramas(texto)
        V = self.tam_vocab + 1
        puntajes = {}
        for c in CLASES:
            tabla = self.conteos[c]
            denom = self.totales[c] + self.alfa * V
            ll = 0.0
            for g in conteos:
                frec = tabla[g] if g in tabla else 0
                ll = ll + conteos[g] * math.log((frec + self.alfa) / denom)
            puntajes[c] = ll
        return puntajes, total

    def predecir(self, texto: str) -> dict:
        ll, n = self.log_verosimilitud(texto)
        if n == 0:
            return {"idioma": None, "probabilidades": {}, "ngramas": 0}
        # puntaje calibrado = temperatura · (log-verosimilitud promedio) + log prior
        s = {}
        maximo = None
        for c in CLASES:
            s[c] = self.temperatura * ll[c] / n + math.log(self.priors[c])
            if maximo is None or s[c] > maximo:
                maximo = s[c]
        # softmax estable
        z = 0.0
        exps = {}
        for c in CLASES:
            exps[c] = math.exp(s[c] - maximo)
            z = z + exps[c]
        mejor, p_mejor = None, -1.0
        probs = {}
        for c in CLASES:
            probs[c] = exps[c] / z
            if probs[c] > p_mejor:
                mejor, p_mejor = c, probs[c]
        # ordenar de mayor a menor sin sorted(): selección simple sobre 3 clases
        ordenadas = {}
        restantes = {}
        for c in CLASES:
            restantes[c] = probs[c]
        for _ in CLASES:
            top = None
            for c in restantes:
                if top is None or restantes[c] > restantes[top]:
                    top = c
            ordenadas[top] = round(restantes[top], 4)
            del restantes[top]
        return {"idioma": mejor, "probabilidades": ordenadas, "ngramas": n}


def _entrenar_desde_archivos() -> NaiveBayesIdioma:
    nb = NaiveBayesIdioma()
    for clase in CLASES:
        # un archivo por idioma, una frase por línea
        with open(config.LANGID_DIR / f"{clase}.txt", encoding="utf-8") as archivo:
            for linea in archivo:
                frase = recortar(linea)
                if frase != "":
                    nb.entrenar_frase(clase, frase)
    # las frases del banco (y sus traducciones al español) también sirven de entrenamiento
    try:
        with open(config.BANCO_PATH, encoding="utf-8") as archivo:
            banco = json.load(archivo)
    except FileNotFoundError:
        banco = {"frases": []}
    for f in banco["frases"]:
        nb.entrenar_frase(f["idioma"], f["frase"])
        for t in f["traducciones"]:
            nb.entrenar_frase("es", t)
    return nb.finalizar()


_modelo = None


def modelo() -> NaiveBayesIdioma:
    global _modelo
    if _modelo is None:
        _modelo = _entrenar_desde_archivos()
    return _modelo


def detectar(texto: str) -> dict:
    """Resultado listo para la interfaz: estado = 'ok' | 'ambiguo' | 'espanol' | 'vacio'."""
    texto = recortar(texto or "")
    n_palabras = len(tokenizar(texto))
    if n_palabras == 0:
        return {"estado": "vacio", "idioma": None, "mensaje": "No escuché ninguna frase. Intenta de nuevo.", "probabilidades": {}}
    r = modelo().predecir(texto)
    idioma, probs = r["idioma"], r["probabilidades"]
    p = probs[idioma] if idioma in probs else 0
    base = {"texto": texto, "probabilidades": probs, "palabras": n_palabras, "umbral": config.LANGID_UMBRAL}
    if n_palabras < config.LANGID_MIN_PALABRAS:
        return {**base, "estado": "ambiguo", "idioma": None, "candidato": idioma,
                "mensaje": "La frase es demasiado corta para saber el idioma. Di una frase un poco más larga."}
    if p < config.LANGID_UMBRAL:
        return {**base, "estado": "ambiguo", "idioma": None, "candidato": idioma,
                "mensaje": f"No estoy seguro del idioma (¿{NOMBRES[idioma]}? {p:.0%}). Di otra frase breve."}
    if idioma == "es":
        return {**base, "estado": "espanol", "idioma": None, "candidato": "es",
                "mensaje": "Eso parece español. Di una frase en inglés o en francés."}
    return {**base, "estado": "ok", "idioma": idioma, "nombre": NOMBRES[idioma].upper(),
            "mensaje": f"Idioma detectado: {NOMBRES[idioma].upper()}."}
