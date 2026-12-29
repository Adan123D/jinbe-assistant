"""
USO OBLIGATORIO DE EXPRESIONES REGULARES (requisito 1.5 de la práctica).

Todos los patrones de este archivo los escribe el equipo; `re` solo los ejecuta.
Cada patrón tiene su validación en tests/test_regex.py.

Dónde se usan:
  - corpus/loader.py ........ limpieza de texto extraído de PDF (guiones, números de página)
  - corpus/segmentador.py ... detección de encabezados de sección y división en oraciones
  - modo_a/consulta.py ...... tipo de pregunta (dato puntual) y extracción de cifras/fechas
  - modo_b/resumen.py ....... intención "resume..." y conteo de palabras (120-200)
  - modo_c/* ................ normalización de transcripciones e intención "repetir/escribir"
"""
import re
import unicodedata

# ---------------------------------------------------------------------------
# Limpieza de texto extraído de PDF
# ---------------------------------------------------------------------------
# palabra cortada al final de línea: "fotosín-\ntesis" -> "fotosíntesis"
RE_GUION_FIN_LINEA = re.compile(r"(\w)-\n(\w)")
# línea que solo contiene un número de página: "  12 ", "Página 3", "- 4 -"
RE_NUM_PAGINA = re.compile(r"^\s*(?:p[áa]g(?:ina)?\.?\s*)?[-–]?\s*\d{1,4}\s*[-–]?\s*$", re.IGNORECASE | re.MULTILINE)
RE_ESPACIOS = re.compile(r"[ \t ]+")
RE_SALTOS_MULTIPLES = re.compile(r"\n{3,}")
# inicio de bibliografía (no se cuenta para el mínimo de palabras)
RE_BIBLIOGRAFIA = re.compile(
    r"^\s*(?:\d+[.)]?\s*)?(referencias(?: bibliogr[áa]ficas)?|bibliograf[íi]a|fuentes consultadas|works cited)\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def limpiar_texto_pdf(texto: str) -> str:
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    texto = RE_GUION_FIN_LINEA.sub(r"\1\2", texto)
    texto = RE_NUM_PAGINA.sub("", texto)
    texto = RE_ESPACIOS.sub(" ", texto)
    texto = RE_SALTOS_MULTIPLES.sub("\n\n", texto)
    return texto.strip()


def quitar_bibliografia(texto: str) -> str:
    m = RE_BIBLIOGRAFIA.search(texto)
    return texto[: m.start()].strip() if m else texto


# ---------------------------------------------------------------------------
# Encabezados y oraciones
# ---------------------------------------------------------------------------
# "1. Introducción", "2.3 Ciclo del agua", "# Título", "CAPÍTULO 2"
RE_ENCABEZADO_NUMERADO = re.compile(r"^\s*(?:#{1,4}\s+|\d+(?:\.\d+)*\.?\s+)([A-ZÁÉÍÓÚÑ][^\n.!?]{2,80})\s*$")
RE_ENCABEZADO_MAYUS = re.compile(r"^\s*([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ0-9 ,:;()-]{3,70})\s*$")

# fin de oración: . ! ? seguido de espacio y mayúscula/¿/¡/comilla, sin cortar abreviaturas comunes
_ABREVIATURAS = r"(?<!\bej\.)(?<!\bSr\.)(?<!\bSra\.)(?<!\bDr\.)(?<!\bDra\.)(?<!\betc\.)(?<!\bvs\.)(?<!\bp\.)(?<!\bpp\.)(?<!\bpág\.)(?<!\bfig\.)(?<!\bFig\.)(?<!\baprox\.)(?<!\bst\.)"
RE_FIN_ORACION = re.compile(r"(?<=[.!?…])" + _ABREVIATURAS + r"\s+(?=[¿¡\"“«(A-ZÁÉÍÓÚÑ0-9])")


def es_encabezado(linea: str) -> str | None:
    """Devuelve el título si la línea parece encabezado de sección, si no None."""
    linea = linea.strip()
    if not linea or len(linea) > 90 or linea.endswith((".", ",", ";")):
        return None
    m = RE_ENCABEZADO_NUMERADO.match(linea)
    if m:
        return m.group(1).strip()
    m = RE_ENCABEZADO_MAYUS.match(linea)
    if m and len(linea.split()) <= 10:
        return m.group(1).strip().capitalize()
    return None


def dividir_oraciones(texto: str) -> list[str]:
    texto = re.sub(r"\s*\n\s*", " ", texto).strip()
    if not texto:
        return []
    return [o.strip() for o in RE_FIN_ORACION.split(texto) if len(o.strip()) > 1]


# ---------------------------------------------------------------------------
# Tokens y conteo de palabras
# ---------------------------------------------------------------------------
# palabra: letras (incl. acentos, ñ, ç) con apóstrofo interno opcional (l'école, don't) o número
RE_PALABRA = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÂÆÇÈÊËÎÏÔŒÙÛŸàâæçèêëîïôœùûÿ]+(?:['’][A-Za-zÀ-ÿœŒ]+)?|\d+(?:[.,]\d+)?")


def tokenizar(texto: str) -> list[str]:
    return RE_PALABRA.findall(texto)


def contar_palabras(texto: str) -> int:
    return len(tokenizar(texto))


# ---------------------------------------------------------------------------
# Modo A: tipo de pregunta y datos puntuales
# ---------------------------------------------------------------------------
RE_PREGUNTA_FECHA = re.compile(r"\b(cu[áa]ndo|en qu[ée] (a[ñn]o|fecha|siglo|d[ée]cada)|qu[ée] (a[ñn]o|fecha))\b", re.IGNORECASE)
RE_PREGUNTA_CANTIDAD = re.compile(r"\b(cu[áa]nt[oa]s?|qu[ée] (porcentaje|cantidad|tama[ñn]o|temperatura|distancia|altura|profundidad)|a qu[ée] (distancia|altura|temperatura))\b", re.IGNORECASE)
RE_PREGUNTA_QUIEN = re.compile(r"\b(qui[ée]n(es)?|qu[ée] (cient[íi]fic[oa]|autor|persona))\b", re.IGNORECASE)
RE_PREGUNTA_DONDE = re.compile(r"\b(d[óo]nde|en qu[ée] (lugar|regi[óo]n|pa[íi]s|continente))\b", re.IGNORECASE)

MESES = r"(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre)"
RE_FECHA = re.compile(
    rf"\b(?:\d{{1,2}} de {MESES}(?: de \d{{3,4}})?|{MESES} de \d{{3,4}}|(?:siglo\s+[IVXLC]+)|(?:en|de|desde|hasta|hacia)\s+(?:el\s+)?(?:a[ñn]o\s+)?\d{{3,4}}(?:\s*(?:a\.?\s?C\.?|d\.?\s?C\.?))?)\b",
    re.IGNORECASE,
)
RE_ANIO = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
UNIDADES = r"(?:%|por ciento|km²?|kil[óo]metros?(?: cuadrados)?|m²?|metros?(?: cuadrados)?|cm|mm|kg|toneladas?|gramos?|°C|grados(?: cent[íi]grados)?|millones|mil millones|miles|a[ñn]os|especies|habitantes|litros?)"
RE_CANTIDAD = re.compile(rf"\b\d{{1,3}}(?:[.,\s]\d{{3}})*(?:[.,]\d+)?\s*{UNIDADES}?(?=\W|$)", re.IGNORECASE)
RE_NOMBRE_PROPIO = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+(?:de|del|la|van|von)?\s*[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)+)")


RE_PREGUNTA_CAUSA = re.compile(r"\b(por ?qu[ée]|para qu[ée]|cu[áa]l es (la )?(raz[óo]n|causa|importancia|funci[óo]n)|a qu[ée] se debe)\b", re.IGNORECASE)
RE_PREGUNTA_DEFINICION = re.compile(r"^\W*(qu[ée] (es|son|significa)|define|defin[ei]ci[óo]n de|en qu[ée] consiste)\b", re.IGNORECASE)
# marcadores en las ORACIONES del corpus que suelen contener la respuesta
RE_MARCADOR_CAUSAL = re.compile(r"\b(porque|debido a|ya que|gracias a|por esa raz[óo]n|por lo tanto|permite[n]?|favorece[n]?|ayuda[n]? a|provoca[n]?)\b", re.IGNORECASE)
RE_MARCADOR_DEFINICION = re.compile(r"\b(es (el|la|un|una) [\wáéíóúñ]+(?: [\wáéíóúñ]+)? (que|mediante|por el|en el)|se define como|consiste en|se denomina|se llama[n]?)\b", re.IGNORECASE)


# "¿Qué es una mantarraya?", "que son las mantarrayas", "define osmorregulación",
# "¿En qué consiste la zona eufótica?", "¿Qué significa pelágico?" -> sujeto = lo que se quiere definir
RE_DEFINICION_SUJETO = re.compile(
    r"^\W*(?:qu[ée]\s+(?:es|son|significa|quiere\s+decir)|def[ií]ne(?:me)?|defin[ei]ci[óo]n\s+de|"
    r"en\s+qu[ée]\s+consisten?|a\s+qu[ée]\s+se\s+le\s+llama)\s+"
    r"(?:(?:un|una|unos|unas|el|la|los|las|lo)\s+)?(?P<sujeto>[^¿?¡!.]+?)\W*$",
    re.IGNORECASE,
)


def sujeto_definicion(pregunta: str) -> str | None:
    """Si la pregunta pide una definición devuelve el término a definir ("mantarraya"), si no None."""
    m = RE_DEFINICION_SUJETO.match(pregunta.strip())
    return m.group("sujeto").strip() if m else None


def patron_definicion(raices_sujeto: list[str]) -> re.Pattern | None:
    """Patrón (sobre texto normalizado, sin acentos) de una oración que define al sujeto:
    «las mantarrayas son…», «la zona eufótica es…», «X se define/denomina/conoce como…»."""
    if not raices_sujeto:
        return None
    sujeto = r"\w*(?:\s+\w+){0,2}?\s+".join(re.escape(r) for r in raices_sujeto) + r"\w*"
    verbo = r"(?:es|son|era|eran|se\s+define[n]?|se\s+denomina[n]?|se\s+conoce[n]?|se\s+llama[n]?|consiste[n]?|significa|constituye[n]?)"
    return re.compile(rf"\b{sujeto}(?:\s*,?\s+[\w,()]+){{0,3}}?\s*,?\s+{verbo}\b")


# oración que continúa a la anterior: «… osmorregulación. Estos son capaces de …»
RE_CONTINUACION = re.compile(r"^(?:estos|estas|este|esta|esto|es decir|dichos?|dichas?|tales|ellos|ellas)\b", re.IGNORECASE)

# palabra interrogativa al inicio (sin acento, como suele llegar escrita o transcrita)
RE_INTERROGATIVA_INICIAL = re.compile(
    r"^(qu[eé]|c[oó]mo|cu[aá]ndo|d[oó]nde|qui[eé]n(?:es)?|cu[aá]l(?:es)?|cu[aá]nt[oa]s?|por\s+qu[eé]|para\s+qu[eé]|"
    r"en\s+qu[eé]|de\s+qu[eé]|a\s+qu[eé])\b",
    re.IGNORECASE,
)
_ACENTUAR = {"que": "qué", "como": "cómo", "cuando": "cuándo", "donde": "dónde", "quien": "quién", "quienes": "quiénes",
             "cual": "cuál", "cuales": "cuáles", "cuanto": "cuánto", "cuanta": "cuánta", "cuantos": "cuántos", "cuantas": "cuántas"}


def normalizar_pregunta(pregunta: str) -> str:
    """Forma canónica de una pregunta para BERT: «que es una mantarraya» -> «¿Qué es una mantarraya?».
    MiniLM es sensible a los signos de interrogación y al acento del interrogativo (la similitud con la
    oración correcta baja de 0.47 a 0.34 sin ellos), así que se restauran antes de codificar."""
    p = RE_ESPACIOS.sub(" ", pregunta).strip().strip("¿?").strip()
    m = RE_INTERROGATIVA_INICIAL.match(p)
    if not m:
        return pregunta.strip()
    palabras = m.group(0).split()
    palabras[-1] = _ACENTUAR.get(palabras[-1].lower(), palabras[-1])
    p = " ".join(palabras) + p[m.end():]
    return "¿" + p[0].upper() + p[1:] + "?"


def bono_marcadores(pregunta: str, oracion: str) -> float:
    """Bono para oraciones cuya forma coincide con lo que pide la pregunta (causa o definición)."""
    if RE_PREGUNTA_CAUSA.search(pregunta) and RE_MARCADOR_CAUSAL.search(oracion):
        return 0.1
    if RE_PREGUNTA_DEFINICION.search(pregunta) and RE_MARCADOR_DEFINICION.search(oracion):
        return 0.1
    return 0.0


def tipo_pregunta(pregunta: str) -> str:
    if RE_PREGUNTA_FECHA.search(pregunta):
        return "fecha"
    if RE_PREGUNTA_CANTIDAD.search(pregunta):
        return "cantidad"
    if RE_PREGUNTA_QUIEN.search(pregunta):
        return "persona"
    if RE_PREGUNTA_DONDE.search(pregunta):
        return "lugar"
    return "general"


def extraer_datos(texto: str, tipo: str) -> list[str]:
    """Extrae los datos puntuales que responde una pregunta de tipo fecha/cantidad/persona."""
    if tipo == "fecha":
        encontrados = [m.group(0) for m in RE_FECHA.finditer(texto)] or RE_ANIO.findall(texto)
    elif tipo == "cantidad":
        encontrados = [m.group(0).strip() for m in RE_CANTIDAD.finditer(texto) if not RE_ANIO.fullmatch(m.group(0).strip())]
    elif tipo == "persona":
        encontrados = RE_NOMBRE_PROPIO.findall(texto)
    else:
        encontrados = []
    vistos, unicos = set(), []
    for e in encontrados:
        if e.lower() not in vistos:
            vistos.add(e.lower())
            unicos.append(e)
    return unicos


# ---------------------------------------------------------------------------
# Modo B: intención de resumen
# ---------------------------------------------------------------------------
RE_SOLICITUD_RESUMEN = re.compile(
    r"^\s*(?:por favor\s*,?\s*)?(?:res[úu]me(?:me)?|resumir|haz(?:me)?\s+un\s+resumen|dame\s+un\s+resumen|genera\s+un\s+resumen|sintetiza|s[íi]ntesis)\s*(?:(?:del|de|sobre|acerca de)\s+)?(?P<tema>.*?)\s*[.?!]*\s*$",
    re.IGNORECASE,
)
RE_DOCUMENTO_N = re.compile(r"\b(?:documento|archivo|doc)\s*(?:n[úu]mero\s*)?(?P<n>\d+|uno|dos|tres|primero|segundo|tercero)\b", re.IGNORECASE)
_NUMS = {"uno": 1, "primero": 1, "dos": 2, "segundo": 2, "tres": 3, "tercero": 3}


def analizar_solicitud_resumen(texto: str) -> dict:
    """Separa el subtema y, si lo hay, el número de documento pedido."""
    m = RE_SOLICITUD_RESUMEN.match(texto)
    tema = (m.group("tema") if m else texto).strip()
    tema = re.sub(r"^(el|la|los|las|lo)\s+", "", tema, flags=re.IGNORECASE)
    doc = None
    md = RE_DOCUMENTO_N.search(texto)
    if md:
        n = md.group("n").lower()
        doc = int(n) if n.isdigit() else _NUMS.get(n)
        tema = RE_DOCUMENTO_N.sub("", tema).strip(" ,.")
    return {"tema": tema, "documento": doc, "es_resumen": bool(m)}


# ---------------------------------------------------------------------------
# Modo C: normalización e intención
# ---------------------------------------------------------------------------
RE_APOSTROFOS = re.compile(r"[’‘`´]")
RE_PUNTUACION = re.compile(r"[^\w\s'-]|_")  # conserva letras con acento, apóstrofo y guion
RE_ESPACIO = re.compile(r"\s+")

RE_INTENCION_REPETIR = re.compile(r"\b(rep[ií]t\w*|repetir|otra vez|de nuevo|nuevamente|una vez m[áa]s|vuelve|volver|escuchar(?:la)? otra|m[áa]s lento|no (?:la )?(?:escuch|entend|o[íi]))", re.IGNORECASE)
RE_INTENCION_ESCRIBIR = re.compile(r"\b(escrib\w*|traduc\w*|ya (?:la )?(?:entend\w*|escuch\w*|tengo)|listo|continuar|siguiente|evaluar)\b", re.IGNORECASE)


def normalizar_transcripcion(texto: str) -> str:
    """Normaliza SIN corregir: minúsculas, apóstrofo único, sin puntuación. Conserva acentos
    porque en francés son errores ortográficos reales que hay que reportar."""
    texto = unicodedata.normalize("NFC", texto)
    texto = RE_APOSTROFOS.sub("'", texto.lower())
    texto = RE_PUNTUACION.sub(" ", texto)
    return RE_ESPACIO.sub(" ", texto).strip()


def detectar_intencion(texto: str) -> str:
    """'repetir', 'escribir' o 'desconocido' a partir de la respuesta hablada del alumno."""
    rep = bool(RE_INTENCION_REPETIR.search(texto))
    esc = bool(RE_INTENCION_ESCRIBIR.search(texto))
    if rep and not esc:
        return "repetir"
    if esc and not rep:
        return "escribir"
    return "desconocido"
