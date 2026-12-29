"""
Clasificación de errores y consejos personalizados para A1 / A2 inicial (secciones 4.2 y 7.5).

Cada diferencia de la alineación se vincula con una REGLA de aprendizaje por medio de reglas
lingüísticas simples (listas de palabras y patrones). El consejo final depende del tipo y la
cantidad de errores: no se muestra siempre el mismo mensaje.
"""
from collections import Counter

from modo_c.alineacion import sin_acentos

# ---------------------------------------------------------------------------
# Catálogo de temas (lo que se recomienda repasar)
# ---------------------------------------------------------------------------
CATALOGO = {
    # inglés
    "presente_simple_3ra": ("A1", "Presente simple: tercera persona", "Con he, she, it (o un nombre) el verbo lleva -s o -es: she goes, he drinks, it has."),
    "articulos_a_an": ("A1", "Artículos a / an", "Usa an antes de sonido vocálico (an apple, an hour) y a antes de consonante (a banana)."),
    "articulos": ("A1", "Artículos a, an, the", "Escucha los artículos cortos: casi no se acentúan, pero cambian el sentido (a book / the book)."),
    "plurales": ("A1", "Plurales", "Después de un número mayor que uno o de palabras como many, two, these, el sustantivo va en plural: two books."),
    "pasado_simple": ("A2", "Pasado simple", "Con yesterday, last week, ago el verbo va en pasado: go → went, buy → bought, play → played."),
    "verbo_to_be": ("A1", "Verbo to be", "I am, you are, he/she/it is, we/they are. Revisa la concordancia con el sujeto."),
    "preposiciones": ("A1", "Preposiciones in / on / at", "on the table (sobre), in the box (dentro), at seven (hora), at the store (punto)."),
    "negacion_do_does": ("A1", "Negación con do / does", "En presente: I don't, she doesn't + verbo base (she doesn't like, no she doesn't likes)."),
    "comparativos": ("A2", "Comparativos", "Adjetivo corto + -er + than (taller than); adjetivo largo: more + adjetivo + than."),
    "adverbios_frecuencia": ("A1", "Adverbios de frecuencia", "always, usually, never van antes del verbo principal: He never drinks coffee."),
    # francés
    "genero_articulos": ("A1", "Género y artículos en francés", "Aprende cada sustantivo con su artículo: une pomme (f.), un livre (m.), la banque, le bus."),
    "concordancia": ("A1", "Concordancia de género y número", "El adjetivo concuerda con el sustantivo: elles sont contentes (fem. plural → -es)."),
    "negacion_ne_pas": ("A1", "Negación ne ... pas", "En francés estándar la negación rodea al verbo: je NE parle PAS. Ante vocal: je n'aime pas."),
    "verbo_etre": ("A1", "Verbo être", "je suis, tu es, il/elle est, nous sommes, vous êtes, ils/elles sont."),
    "verbo_avoir": ("A1", "Verbo avoir", "j'ai, tu as, il/elle a, nous avons, vous avez, ils/elles ont."),
    "passe_compose": ("A2", "Passé composé", "avoir/être + participio: nous avons acheté (no acheter). Hier indica pasado."),
    "elision": ("A1", "Elisión (l', j', d', n')", "Ante vocal o h muda, le/la/je/de/ne pierden la vocal: l'école, j'aime, d'accord."),
    "acentos": ("A1", "Acentos en francés", "é (fermé), è/ê (ouvert), à, ç cambian la escritura y a veces el sentido: à (a) / a (tiene)."),
    "plurales_fr": ("A1", "Plurales en francés", "La -s del plural casi no se pronuncia: fíjate en el artículo (le chat / les chats) para saber si es plural."),
    "preposiciones_lugar": ("A1", "Preposiciones de lugar", "à côté de (al lado de), devant (enfrente), derrière (atrás), dans (dentro)."),
    "verbos_basicos": ("A1", "Verbos frecuentes en presente", "prendre: je prends, il/elle prend, nous prenons. Repasa las terminaciones."),
    # generales
    "ortografia": ("A1", "Ortografía", "Revisa letra por letra las palabras que escribiste distinto; escribe la palabra correcta tres veces."),
    "omision_palabras": ("A1", "Palabras cortas omitidas", "Las palabras cortas (artículos, preposiciones, auxiliares) se pierden al escuchar; en la 2ª escucha concéntrate en ellas."),
    "insercion_palabras": ("A1", "Palabras añadidas", "Escribe solo lo que escuchas; no completes la frase con lo que crees que debería decir."),
    "comprension_auditiva": ("A1", "Comprensión auditiva y vocabulario", "Escuchaste una palabra distinta: repasa el vocabulario del tema y usa las escuchas lentas."),
    "comprension_significado": ("A1", "Comprensión del significado", "Revisa tiempo, cantidad y negación: son los datos que más cambian el sentido de una frase."),
}

# ---------------------------------------------------------------------------
# Listas de apoyo
# ---------------------------------------------------------------------------
EN_PASADOS = {"went": "go", "bought": "buy", "ate": "eat", "had": "have", "was": "is", "were": "are", "saw": "see",
              "did": "do", "made": "make", "took": "take", "came": "come", "got": "get", "drank": "drink", "said": "say"}
EN_SUJETOS_3RA = {"he", "she", "it"}
EN_PLURAL_PREVIOS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "many", "some", "these",
                     "those", "few", "several", "all", "my", "your", "our", "their", "green", "red", "blue", "black",
                     "white", "big", "small", "new", "old"}
EN_TO_BE = {"am", "is", "are", "was", "were", "be"}
EN_PREP = {"in", "on", "at", "to", "into", "from"}
FR_PARES_GENERO = [{"un", "une"}, {"le", "la"}, {"mon", "ma"}, {"ton", "ta"}, {"son", "sa"}, {"ce", "cette"},
                   {"il", "elle"}, {"ils", "elles"}, {"du", "de"}, {"au", "à"}]
FR_ETRE = {"suis", "es", "est", "sommes", "êtes", "sont", "être"}
FR_AVOIR = {"ai", "as", "a", "avons", "avez", "ont", "avoir"}
FR_ELIDIBLES = {"le", "la", "je", "de", "ne", "me", "te", "se", "que"}


def _clasificar_en(p: dict, ref_tokens: list[str]) -> str:
    r, h, op = p["ref"], p["hyp"], p["op"]
    prev = ref_tokens[p["pos"] - 1] if p["pos"] > 0 and p["pos"] - 1 < len(ref_tokens) else ""
    if op == "omision":
        if r in {"a", "an", "the"}:
            return "articulos"
        if r in {"not", "don't", "doesn't", "never"}:
            return "negacion_do_does"
        if r in EN_PREP:
            return "preposiciones"
        if r in EN_TO_BE:
            return "verbo_to_be"
        return "omision_palabras"
    if op == "insercion":
        return "insercion_palabras"
    if {r, h} <= {"a", "an"}:
        return "articulos_a_an"
    if {r, h} <= {"a", "an", "the"}:
        return "articulos"
    if r in EN_PASADOS and h in {EN_PASADOS[r], EN_PASADOS[r] + "s", EN_PASADOS[r] + "es"} or (r.endswith("ed") and h in {r[:-2], r[:-1]}):
        return "pasado_simple"
    if r in EN_TO_BE and h in EN_TO_BE:
        return "verbo_to_be"
    if r in EN_PREP and h in EN_PREP:
        return "preposiciones"
    if (r, h) in {("does", "do"), ("doesn't", "don't")}:
        return "negacion_do_does" if "n't" in r else "presente_simple_3ra"
    if (r, h) in {("has", "have"), ("goes", "go")} or ((r.endswith("s") and h == r[:-1]) or (r.endswith("es") and h == r[:-2])):
        return "plurales" if prev in EN_PLURAL_PREVIOS else "presente_simple_3ra"
    if r.endswith("er") and h == r[:-2] or (r == "than" and h in {"that", "then", "dan"}):
        return "comparativos"
    if p.get("clase") in {"ortografia", "acento"}:
        return "ortografia"
    return "comprension_auditiva"


def _clasificar_fr(p: dict, ref_tokens: list[str]) -> str:
    r, h, op = p["ref"], p["hyp"], p["op"]
    if op == "omision":
        if r in {"ne", "n'"} or r.startswith("n'") or r == "pas":
            return "negacion_ne_pas"
        if r in {"un", "une", "le", "la", "les", "du", "des"}:
            return "genero_articulos"
        if r in FR_ETRE:
            return "verbo_etre"
        if r in FR_AVOIR:
            return "verbo_avoir"
        return "omision_palabras"
    if op == "insercion":
        return "insercion_palabras"
    if any({r, h} <= par for par in FR_PARES_GENERO):
        return "genero_articulos"
    if "'" in r and (h in FR_ELIDIBLES or h == r.replace("'", "") or h == r.split("'")[1]):
        return "elision"
    if r in FR_ETRE and h in FR_ETRE:
        return "verbo_etre"
    if r in FR_AVOIR and h in FR_AVOIR:
        return "verbo_avoir"
    if (r in FR_ETRE and h in FR_AVOIR) or (r in FR_AVOIR and h in FR_ETRE):
        return "verbo_avoir" if r in FR_AVOIR else "verbo_etre"
    if r.endswith("é") and h.endswith(("er", "ez", "e", "ai", "es")) and sin_acentos(r)[:-1] == sin_acentos(h)[: len(r) - 1]:
        return "passe_compose"
    if p.get("clase") == "acento":
        return "acentos"
    if h + "e" == r or h + "es" == r or r + "e" == h or r + "es" == h:
        return "concordancia"
    if (r.endswith(("s", "x")) and h == r[:-1]) or (h.endswith(("s", "x")) and r == h[:-1]):
        return "plurales_fr"
    if p.get("clase") == "ortografia":
        return "ortografia"
    return "comprension_auditiva"


def clasificar_errores(idioma: str, alineacion: list[dict], referencia_normalizada: str) -> list[dict]:
    ref_tokens = referencia_normalizada.split()
    errores = []
    clasificador = _clasificar_en if idioma == "en" else _clasificar_fr
    for k, p in enumerate(alineacion):
        if p["op"] == "ok":
            continue
        tipo = clasificador(p, ref_tokens)
        # "le école" en lugar de "l'école": la palabra añadida también es un error de elisión
        sig = alineacion[k + 1] if k + 1 < len(alineacion) else None
        if (idioma == "fr" and p["op"] == "insercion" and p["hyp"] in FR_ELIDIBLES and sig
                and sig["op"] == "sustitucion" and "'" in (sig["ref"] or "")):
            tipo = "elision"
        nivel, tema, _ = CATALOGO[tipo]
        if p["op"] == "sustitucion":
            detalle = f"«{p['hyp']}» → «{p['ref']}»"
        elif p["op"] == "omision":
            detalle = f"faltó «{p['ref']}»"
        else:
            detalle = f"sobra «{p['hyp']}»"
        errores.append({"op": p["op"], "tipo": tipo, "tema": tema, "nivel": nivel, "detalle": detalle,
                        "clase": p.get("clase")})
    return errores


def generar_consejos(frase: dict, errores: list[dict], transcripcion: dict, traduccion: dict, escuchas: int) -> dict:
    conteo = Counter(e["tipo"] for e in errores)
    recomendaciones = []
    for tipo, n in conteo.most_common():
        nivel, tema, consejo = CATALOGO[tipo]
        recomendaciones.append({"tipo": tipo, "tema": tema, "nivel": nivel, "veces": n, "consejo": consejo})

    # alteraciones del significado en la traducción
    criticas = [u for u in traduccion["unidades"] if u["critica"] and u["estado"] in {"alterado", "omitido"}]
    if criticas or traduccion["alteraciones"]:
        nivel, tema, consejo = CATALOGO["comprension_significado"]
        datos = ", ".join(u["descripcion"] for u in criticas)
        recomendaciones.append({"tipo": "comprension_significado", "tema": tema, "nivel": nivel, "veces": len(criticas) or 1,
                                "consejo": consejo + (f" En tu traducción cambió: {datos}." if datos else "")})

    wer = transcripcion["wer"]
    fid_t = traduccion["fidelidad"]
    n = len(errores)
    # mensaje principal: depende de cantidad y tipo de errores, de la traducción y de las escuchas
    if n == 0 and fid_t >= 90:
        principal = ("¡Excelente! Transcribiste y tradujiste la frase sin errores"
                     + (" con una sola escucha." if escuchas == 1 else f" usando {escuchas} escuchas.")
                     + f" Siguiente reto: practica más frases de «{CATALOGO.get(frase.get('regla', ''), ('', frase.get('tema', ''), ''))[1] or frase.get('tema')}» sin pedir repetición.")
    elif n == 0:
        principal = "Escuchaste perfecto la frase, pero la traducción perdió parte del sentido. Concéntrate en el significado de cada parte (quién, qué, cuándo)."
    elif wer > 50:
        principal = (f"Hubo {n} diferencias en la transcripción (WER {wer} %). Antes de la gramática, trabaja la comprensión auditiva: "
                     "escucha frases cortas del tema, primero lentas y luego a velocidad normal.")
    else:
        top = recomendaciones[0]
        extra = f" Fue el error más frecuente ({top['veces']} vez/veces)." if top["veces"] > 1 else ""
        principal = f"Repasa «{top['tema']}» ({top['nivel']}): {top['consejo']}{extra}"
        if fid_t >= 80:
            principal += " Aun así, entendiste bien el sentido de la frase."

    if escuchas == 3 and n > 0:
        principal += " Necesitaste las tres escuchas: practica dictados cortos para ganar velocidad."
    return {"principal": principal, "recomendaciones": recomendaciones, "total_errores": n,
            "conteo_por_tipo": dict(conteo)}
