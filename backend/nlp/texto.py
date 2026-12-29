"""Normalización y vocabulario para recuperación en español (modos A y B)."""
import unicodedata

from nlp.regex_utils import tokenizar

STOPWORDS_ES = set("""
a al algo algunas algunos ante antes como con contra cual cuales cuando de del desde donde durante e el ella
ellas ellos en entre era eran es esa esas ese eso esos esta estas este esto estos fue fueron ha han hasta hay
la las le les lo los mas me mi mis mucho muchos muy ni no nos o os otra otras otro otros para pero poco por
porque que quien quienes se ser si sin sobre son su sus tambien tan tanto te tiene tienen todo todos tu tus
un una unas uno unos y ya yo puede pueden cada mismo misma asi aun bien solo segun tras ademas sino
cual cuál qué que cómo como cuándo dónde quién por qué explica explicame dime describe hablame habla acerca
informacion documento documentos texto resume resumen existe existen hace hacen obtienen ofrecen forma formas manera
""".split())

PALABRAS_PREGUNTA = {"que", "como", "cuando", "donde", "quien", "quienes", "cual", "cuales", "cuanto",
                     "cuantos", "cuanta", "cuantas", "porque", "por"}


def quitar_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFD", texto)
    sin = "".join(c for c in nfkd if unicodedata.category(c) != "Mn" or c == "̃")  # conserva la tilde de la ñ
    return unicodedata.normalize("NFC", sin)


def normalizar(texto: str) -> str:
    return quitar_acentos(texto.lower())


def raiz(palabra: str) -> str:
    """Lematizador ligero por reglas (plurales y género) para comparar términos.
    No pretende ser exacto: solo agrupa 'polinizador/polinizadores', 'especie/especies'."""
    p = palabra
    if len(p) > 5 and p.endswith("ciones"):
        return p[:-6] + "cion"
    if len(p) > 4 and p.endswith("es") and p[-3] not in "aeiou":
        p = p[:-2]
    elif len(p) > 3 and p.endswith("s"):
        p = p[:-1]
    if len(p) > 4 and p[-1] in "ao":
        p = p[:-1]
    return p


def terminos(texto: str, quitar_stop: bool = True, raices: bool = True) -> list[str]:
    """Tokens normalizados (minúsculas, sin acentos), sin stopwords y con raíz ligera
    (raices=False devuelve la palabra normalizada completa)."""
    salida = []
    for t in tokenizar(normalizar(texto)):
        if quitar_stop and (t in STOPWORDS_ES or len(t) < 3):
            continue
        salida.append(raiz(t) if raices else t)
    return salida
