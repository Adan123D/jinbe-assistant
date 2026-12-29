"""
Fidelidad textual de la transcripción (Anexo 7.1 y 7.2). IMPLEMENTACIÓN PROPIA,
sin métodos auxiliares (append, join, split, reverse...) ni sum: matrices de numpy y ciclos.

  - Levenshtein por caracteres con programación dinámica:  F = 100 * (1 - D / max(|a|,|b|))
  - WER por palabras con alineación (S, D, I):            WER = (S + D + I) / N
                                                           fidelidad = 100 * max(0, 1 - WER)
La alineación conserva qué palabra se sustituyó, omitió o añadió, para poder explicar el error.
"""
import unicodedata

import numpy as np

from modo_c.langid_nb import palabras
from nlp.regex_utils import normalizar_transcripcion


def _minimo3(a: int, b: int, c: int) -> int:
    m = a
    if b < m:
        m = b
    if c < m:
        m = c
    return m


def matriz_levenshtein(a, b) -> np.ndarray:
    """Matriz D de (|a|+1) x (|b|+1). Sirve para cadenas (caracteres) o arreglos (palabras)."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            costo = 0 if a[i - 1] == b[j - 1] else 1
            D[i][j] = _minimo3(D[i - 1][j] + 1,          # eliminación
                               D[i][j - 1] + 1,          # inserción
                               D[i - 1][j - 1] + costo)  # sustitución / coincidencia
    return D


def levenshtein(a, b) -> int:
    return int(matriz_levenshtein(a, b)[len(a)][len(b)])


def similitud_caracteres(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    mayor = len(a) if len(a) > len(b) else len(b)
    return 1 - levenshtein(a, b) / mayor


def sin_acentos(t: str) -> str:
    salida = ""
    for c in unicodedata.normalize("NFD", t):
        if unicodedata.category(c) != "Mn":
            salida = salida + c
    return salida


def alinear_palabras(ref: list, hyp: list) -> list:
    """Alineación mínima por palabras con retroceso. Cada paso: ok | sustitucion | omision | insercion."""
    n, m = len(ref), len(hyp)
    D = matriz_levenshtein(ref, hyp)
    # el camino tiene a lo más n + m pasos: se llena desde el final hacia el inicio
    pasos = np.empty(n + m, dtype=object)
    k = n + m
    i, j = n, m
    while i > 0 or j > 0:
        k = k - 1
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            op = "ok" if ref[i - 1] == hyp[j - 1] else "sustitucion"
            pasos[k] = {"op": op, "ref": ref[i - 1], "hyp": hyp[j - 1], "pos": i - 1}
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            pasos[k] = {"op": "omision", "ref": ref[i - 1], "hyp": None, "pos": i - 1}
            i = i - 1
        else:
            pasos[k] = {"op": "insercion", "ref": None, "hyp": hyp[j - 1], "pos": i}
            j = j - 1
    pasos = pasos[k:]
    # clasificar las sustituciones: acento, ortografía (palabra parecida) o palabra distinta
    for p in pasos:
        if p["op"] == "sustitucion":
            if sin_acentos(p["ref"]) == sin_acentos(p["hyp"]):
                p["clase"] = "acento"
            elif similitud_caracteres(p["ref"], p["hyp"]) >= 0.5:
                p["clase"] = "ortografia"
            else:
                p["clase"] = "palabra_distinta"
    return list(pasos)


def a_arreglo(texto: str) -> np.ndarray:
    """Palabras de un texto en un arreglo de numpy (sin split): primero cuenta, luego llena."""
    total = 0
    for _ in palabras(texto):
        total = total + 1
    arr = np.empty(total, dtype=object)
    i = 0
    for w in palabras(texto):
        arr[i] = w
        i = i + 1
    return arr


def evaluar_transcripcion(referencia: str, intento: str) -> dict:
    ref_n = normalizar_transcripcion(referencia)
    hyp_n = normalizar_transcripcion(intento)
    ref, hyp = a_arreglo(ref_n), a_arreglo(hyp_n)
    pasos = alinear_palabras(ref, hyp)
    S = D = I = 0
    for p in pasos:
        if p["op"] == "sustitucion":
            S = S + 1
        elif p["op"] == "omision":
            D = D + 1
        elif p["op"] == "insercion":
            I = I + 1
    N = len(ref) if len(ref) > 0 else 1
    wer = (S + D + I) / N
    fid_pal = 1 - wer if wer < 1 else 0.0
    d_car = levenshtein(ref_n, hyp_n)
    mayor = len(ref_n) if len(ref_n) > len(hyp_n) else len(hyp_n)
    if mayor == 0:
        mayor = 1
    f_car = 100 * (1 - d_car / mayor)
    if f_car < 0:
        f_car = 0.0
    return {
        "referencia_normalizada": ref_n,
        "intento_normalizado": hyp_n,
        "alineacion": pasos,  # lista de dicts (se envía como JSON a la interfaz)
        "sustituciones": S, "omisiones": D, "inserciones": I, "N": N,
        "wer": round(wer * 100, 1),
        "fidelidad_palabras": round(100 * fid_pal, 1),
        "distancia_caracteres": d_car,
        "fidelidad_caracteres": round(f_car, 1),
        "exacta": S + D + I == 0,
        "explicacion": (f"WER = (S + D + I) / N = ({S} + {D} + {I}) / {N} = {wer * 100:.1f} %. "
                        f"Fidelidad orientativa = 100 × max(0, 1 − WER) = {100 * fid_pal:.1f} %. "
                        f"Levenshtein por caracteres = {d_car} → {f_car:.1f} % de coincidencia de caracteres."),
    }
