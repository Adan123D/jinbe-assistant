"""
Fidelidad semántica de la traducción al español (Anexo 7.3 y 7.4).

Criterio: se evalúa que SE ENTIENDA LA IDEA, no que la traducción coincida palabra por palabra.

1. Unidades de significado (método principal, explicable):
   Cada frase del banco trae sus unidades (sujeto, acción, objeto, lugar, tiempo, frecuencia,
   cantidad, negación...) con variantes válidas en español de México. Una unidad se conserva si
   alguna variante aparece en la traducción del alumno (tolerando errores de dedo y orden libre).
   Pesos: acción y unidades críticas = 1.5; sujeto omisible = 0.5; resto = 1.
   Alteraciones que cambian el sentido se penalizan aunque el resto se parezca:
   número distinto, negación agregada o eliminada, frecuencia opuesta (siempre/nunca).
2. BERT (MiniLM multilingüe) con similitud coseno como verificación complementaria.
   NO es una probabilidad de traducción correcta: solo indica proximidad semántica y sirve
   para avisar cuando el alumno usó una equivalencia válida no prevista en las variantes.
"""
import re

from modo_c.alineacion import similitud_caracteres
from nlp import embeddings
from nlp.texto import quitar_acentos

PESOS = {"accion": 1.5}
NUMEROS = {"uno", "una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce",
           "veinte", "cien", "mil"} | {str(i) for i in range(0, 101)}
NEGACIONES = {"no", "nunca", "jamas", "ni", "tampoco", "nadie", "nada"}
OPUESTOS = [({"siempre", "diario", "diariamente", "todos"}, {"nunca", "jamas"})]
EXPLICACION_TIPO = {
    "sujeto": "quién realiza la acción", "accion": "la acción (verbo)", "objeto": "el objeto o cosa",
    "lugar": "el lugar", "tiempo": "cuándo ocurre", "frecuencia": "con qué frecuencia",
    "cantidad": "la cantidad", "negacion": "la negación", "cualidad": "la característica (adjetivo)",
    "relacion": "la relación de lugar", "comparado": "con quién se compara", "compania": "con quién",
    "finalidad": "para qué", "estado": "cómo se siente", "modo": "de qué manera",
}


def _norm(t: str) -> list[str]:
    t = quitar_acentos(t.lower()).replace("ñ", "n")
    return re.findall(r"[a-z0-9]+", t)


def _coincide_token(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4:
        return similitud_caracteres(a, b) >= 0.75
    return False


def _contiene(tokens: list[str], variante: str) -> bool:
    """La variante aparece en orden dentro de una ventana (permite una palabra intermedia)."""
    v = _norm(variante)
    if not v:
        return False
    for inicio in range(len(tokens)):
        if not _coincide_token(tokens[inicio], v[0]):
            continue
        k, j = 1, inicio + 1
        while k < len(v) and j < len(tokens) and j - inicio <= len(v) + 1:
            if _coincide_token(tokens[j], v[k]):
                k += 1
            j += 1
        if k == len(v):
            return True
    return False


def evaluar_traduccion(frase: dict, traduccion: str) -> dict:
    tokens = _norm(traduccion)
    referencias = frase["traducciones"]
    ref_tokens = set(t for r in referencias for t in _norm(r))
    unidades, total, conservado = [], 0.0, 0.0

    for u in frase["unidades"]:
        tipo = u["tipo"]
        critica = u.get("critica", False)
        peso = 0.5 if u.get("omisible") else (1.5 if critica else PESOS.get(tipo, 1.0))
        hallada = next((v for v in u["variantes"] if _contiene(tokens, v)), None)
        estado = "conservado" if hallada else "alterado" if tokens else "omitido"
        if not hallada and u.get("omisible"):
            # en español el sujeto puede omitirse: se acepta si la acción está presente
            accion = next((x for x in frase["unidades"] if x["tipo"] == "accion"), None)
            if accion is None or any(_contiene(tokens, v) for v in accion["variantes"]):
                estado, hallada = "implicito", "(sujeto implícito en el verbo)"
        if not hallada and tokens:
            estado = "omitido" if tipo in {"negacion"} else "alterado"
        total += peso
        if estado in {"conservado", "implicito"}:
            conservado += peso
        unidades.append({"tipo": tipo, "descripcion": EXPLICACION_TIPO.get(tipo, tipo), "esperado": u["variantes"][0],
                         "encontrado": hallada, "estado": estado, "critica": critica, "peso": peso})

    # Alteraciones de sentido que no dependen de las unidades
    alteraciones = []
    nums_alumno = {t for t in tokens if t in NUMEROS} - {"una", "uno"}
    nums_ref = {t for t in ref_tokens if t in NUMEROS} - {"una", "uno"}
    if nums_alumno - nums_ref:
        alteraciones.append(f"Cantidad distinta: escribiste «{', '.join(sorted(nums_alumno - nums_ref))}».")
    tiene_neg_ref = bool(ref_tokens & NEGACIONES)
    tiene_neg_alumno = bool(set(tokens) & NEGACIONES)
    if tiene_neg_alumno and not tiene_neg_ref:
        alteraciones.append("Agregaste una negación que la frase original no tiene; cambia el sentido.")
    if tiene_neg_ref and not tiene_neg_alumno and tokens:
        alteraciones.append("Falta la negación: tu traducción afirma lo contrario de la frase original.")
    for a, b in OPUESTOS:
        if (ref_tokens & a and set(tokens) & b) or (ref_tokens & b and set(tokens) & a):
            alteraciones.append("La frecuencia quedó invertida (siempre ↔ nunca).")
    penalizacion = 15 * len(alteraciones)

    porcentaje = max(0.0, 100 * conservado / total - penalizacion) if total else 0.0
    n_ok = sum(u["estado"] in {"conservado", "implicito"} for u in unidades)

    # Comprobación complementaria con BERT
    coseno = None
    emb = embeddings.codificar([traduccion] + referencias) if traduccion.strip() else None
    if emb is not None:
        coseno = round(float(max(embeddings.coseno(emb[:1], emb[1:])[0])), 3)
    nota_bert = None
    if coseno is not None and coseno >= 0.85 and porcentaje < 60 and not alteraciones:
        nota_bert = ("BERT indica alta proximidad semántica: es posible que hayas usado una equivalencia válida "
                     "que no está en las variantes previstas. Pide revisión al docente.")

    return {
        "fidelidad": round(porcentaje, 1),
        "unidades_conservadas": n_ok,
        "unidades_totales": len(unidades),
        "unidades": unidades,
        "alteraciones": alteraciones,
        "similitud_coseno_bert": coseno,
        "nota_bert": nota_bert,
        "explicacion": (f"Se conservaron {n_ok} de {len(unidades)} unidades de significado. "
                        f"Fidelidad = 100 × peso conservado / peso total ({conservado:g}/{total:g})"
                        + (f" − {penalizacion} por alteraciones de sentido" if penalizacion else "")
                        + f" = {porcentaje:.1f} %. Pesos: acción y unidades críticas 1.5; sujeto omisible 0.5; resto 1."),
        "referencias": referencias,
    }
