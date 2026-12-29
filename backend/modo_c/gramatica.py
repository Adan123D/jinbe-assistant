"""
Revisión ortográfica de apoyo para el inciso C (componente auxiliar permitido, sección 1.5).

Modos (config.CORRECTOR):
  - "diccionario" (por defecto): pyspellchecker con diccionarios de inglés y francés. Funciona sin
    internet, sin Java y sin límites de uso. Las sugerencias se ordenan usando la frase original del
    ejercicio: si una palabra mal escrita se parece a una palabra de la frase (distancia de edición
    ≤ 2), se sugiere esa («evry» → «every», «pome» → «pomme»).
  - "languagetool": LanguageTool (Anexo 6). Se usa en modo local (Java 17+) o remoto (API pública
    con límites) según config.LANGUAGETOOL_MODO.
  - "off": desactivado.
Como indica el Anexo 6.2, esta revisión se aplica DESPUÉS de comparar con la frase objetivo y no es la
única referencia: los errores de gramática y concordancia los explican las reglas propias del equipo.
"""
import logging
import re

import config
from modo_c.alineacion import levenshtein

log = logging.getLogger(__name__)
NOMBRES_IDIOMA = {"en": "inglés", "fr": "francés"}
RE_PALABRA = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœŒ]+")


# --------------------------------------------------------------------------- diccionario
_diccionarios: dict = {}


def _diccionario(idioma: str):
    if idioma not in _diccionarios:
        try:
            from spellchecker import SpellChecker

            _diccionarios[idioma] = SpellChecker(language=idioma)
        except Exception as e:
            log.warning("Diccionario no disponible para %s: %s", idioma, e)
            _diccionarios[idioma] = None
    return _diccionarios[idioma]


def _palabras(texto: str) -> list[str]:
    # «l'école» → «l», «école»; «don't» → «don», «t»: se revisan solo palabras de 2+ letras
    return [w for w in RE_PALABRA.findall(texto) if len(w) > 1]


def _revisar_diccionario(texto: str, idioma: str, referencia: str | None) -> dict:
    d = _diccionario(idioma)
    if d is None:
        return {"disponible": False, "fuente": "diccionario", "coincidencias": [], "propuesta": None}
    ref = {w.lower() for w in _palabras(referencia or "")}
    coincidencias, propuesta = [], texto
    vistas = set()
    for palabra in _palabras(texto):
        p = palabra.lower()
        if p in vistas or p in ref or d.known([p]):
            continue
        vistas.add(p)
        # primero, la palabra de la frase original más parecida; después, el diccionario
        cercanas = sorted((levenshtein(p, r), r) for r in ref)
        sugerencias = [r for dist, r in cercanas if dist <= 2][:1]
        for c in sorted(d.candidates(p) or [], key=lambda c: -d.word_usage_frequency(c)):
            if c not in sugerencias and c != p:
                sugerencias.append(c)
        sugerencias = sugerencias[:3]
        coincidencias.append({
            "regla": "ORTOGRAFIA",
            "categoria": "ortografía",
            "mensaje": f"«{palabra}» no está en el diccionario de {NOMBRES_IDIOMA.get(idioma, idioma)}.",
            "fragmento": palabra,
            "sugerencias": sugerencias,
        })
        if sugerencias:
            propuesta = re.sub(rf"\b{re.escape(palabra)}\b", sugerencias[0], propuesta, count=1)
    return {"disponible": True, "fuente": "diccionario", "coincidencias": coincidencias,
            "propuesta": propuesta if coincidencias else None}


# --------------------------------------------------------------------------- LanguageTool
_herramientas: dict = {}
_fallo: set = set()
CODIGOS = {"en": "en-US", "fr": "fr"}
CATEGORIAS = {
    "TYPOS": "ortografía", "GRAMMAR": "gramática", "AGREEMENT": "concordancia", "CONFUSED_WORDS": "palabras confundidas",
    "PUNCTUATION": "puntuación", "CASING": "mayúsculas", "STYLE": "estilo", "TYPOGRAPHY": "tipografía",
    "MISC": "otros", "SEMANTICS": "sentido", "REDUNDANCY": "redundancia", "COLLOCATIONS": "colocaciones",
}
IGNORAR = {"UPPERCASE_SENTENCE_START", "PUNCTUATION_PARAGRAPH_END", "WHITESPACE_RULE", "FRENCH_WHITESPACE",
           "COMMA_PARENTHESIS_WHITESPACE", "EN_QUOTES", "APOS_TYP", "FR_SPELLING_RULE_APOS"}


def _herramienta(idioma: str):
    if idioma in _fallo:
        return None
    if idioma in _herramientas:
        return _herramientas[idioma]
    try:
        import language_tool_python as ltp

        codigo = CODIGOS[idioma]
        h = ltp.LanguageToolPublicAPI(codigo) if config.LANGUAGETOOL_MODO == "remoto" else ltp.LanguageTool(codigo)
        _herramientas[idioma] = h
        return h
    except Exception as e:
        log.warning("LanguageTool no disponible para %s: %s", idioma, e)
        _fallo.add(idioma)
        return None


def _regla(m) -> str:
    return getattr(m, "rule_id", None) or getattr(m, "ruleId", "")


def _revisar_languagetool(texto: str, idioma: str) -> dict:
    vacio = {"disponible": False, "fuente": "languagetool", "coincidencias": [], "propuesta": None}
    h = _herramienta(idioma)
    if h is None:
        return vacio
    try:
        matches = h.check(texto)
    except Exception as e:
        log.warning("Error en LanguageTool: %s", e)
        return vacio
    salida = []
    for m in matches:
        regla = _regla(m)
        if regla in IGNORAR:
            continue
        cat = getattr(m, "category", "MISC")
        offset = getattr(m, "offset", 0)
        largo = getattr(m, "errorLength", getattr(m, "error_length", 0))
        salida.append({"regla": regla, "categoria": CATEGORIAS.get(cat, cat.lower()), "mensaje": m.message,
                       "fragmento": texto[offset:offset + largo], "sugerencias": list(m.replacements[:3])})
    try:
        import language_tool_python as ltp

        propuesta = ltp.utils.correct(texto, [m for m in matches if _regla(m) not in IGNORAR])
    except Exception:
        propuesta = None
    return {"disponible": True, "fuente": "languagetool", "coincidencias": salida, "propuesta": propuesta}


# --------------------------------------------------------------------------- interfaz
def disponible() -> bool:
    return config.CORRECTOR != "off"


def revisar(texto: str, idioma: str, referencia: str | None = None) -> dict:
    """Revisa el intento del estudiante. `referencia` es la frase original del ejercicio."""
    if config.CORRECTOR == "off" or not texto.strip():
        return {"disponible": False, "fuente": config.CORRECTOR, "coincidencias": [], "propuesta": None}
    if config.CORRECTOR == "languagetool":
        return _revisar_languagetool(texto, idioma)
    return _revisar_diccionario(texto, idioma, referencia)
