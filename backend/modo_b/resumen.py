"""
Inciso B. Síntesis de contenidos académicos (120 a 200 palabras, al menos dos párrafos).

Pipeline:
  1. Regex   -> interpreta la solicitud ("Resume ...", "resumen del documento 2").
  2. TF-IDF  -> elige los fragmentos del documento/subtema y extrae términos clave.
  3. LDA     -> temas dominantes de esos fragmentos y sus palabras (se muestran en pantalla).
  4. Puntaje de cada oración = relevancia con la solicitud + cobertura de términos clave/temas
               + centralidad semántica (BERT, si está disponible).
  5. MMR     -> selecciona oraciones relevantes y poco redundantes hasta 120-200 palabras.
  6. Se ordenan en el orden original del documento, se reparten en dos párrafos y se agregan
     conectores al inicio de párrafo (sin agregar información).
"""
import numpy as np

import config
from corpus.indice import IndiceCorpus
from modo_b.lda_temas import ModeloTemas
from nlp import embeddings
from nlp.regex_utils import analizar_solicitud_resumen, contar_palabras
from nlp.texto import terminos

CONECTORES_P2 = ["Por otra parte,", "Asimismo,", "Además,", "En este sentido,"]

_modelo_temas: dict[int, ModeloTemas] = {}


def obtener_temas(indice: IndiceCorpus) -> ModeloTemas:
    clave = id(indice)
    if clave not in _modelo_temas:
        _modelo_temas.clear()
        _modelo_temas[clave] = ModeloTemas([f.texto for f in indice.fragmentos])
    return _modelo_temas[clave]


def _sim_con_titulos(indice: IndiceCorpus, tema: str) -> np.ndarray:
    """TF-IDF + bono si el subtema coincide con el título del documento o de la sección."""
    sims = indice.sim_fragmentos(tema)
    t = set(terminos(tema))
    if t:
        bono = np.array([len(t & set(terminos(f.titulo_doc + " " + f.seccion))) / len(t) for f in indice.fragmentos])
        sims = sims + 0.2 * bono
    return sims


def _seleccionar_fragmentos(indice: IndiceCorpus, tema: str, doc: int | None) -> list[int]:
    if doc is not None:
        ids = [f.id for f in indice.fragmentos if f.doc_id == doc]
        if not tema:
            return ids
        sims = _sim_con_titulos(indice, tema)
        return [i for i in sorted(ids, key=lambda i: -sims[i]) if sims[i] > 0][:4] or ids
    if not tema:
        return [f.id for f in indice.fragmentos]
    sims = _sim_con_titulos(indice, tema)
    orden = [int(i) for i in np.argsort(sims)[::-1] if sims[i] > 0]
    if not orden:
        return []
    corte = sims[orden[0]] * 0.35
    return [i for i in orden if sims[i] >= corte][:4]


def _con_conector(oracion: str, conector: str) -> str:
    if any(oracion.lower().startswith(c.lower().rstrip(",")) for c in CONECTORES_P2 + ["En resumen", "Finalmente", "Sin embargo"]):
        return oracion
    primera = oracion.split()[0] if oracion.split() else ""
    # solo se pasa a minúscula si la primera palabra es común (no nombres propios ni siglas)
    if primera.lower() in STOP_INICIO:
        oracion = oracion[0].lower() + oracion[1:]
    return f"{conector} {oracion}"


STOP_INICIO = {"el", "la", "los", "las", "un", "una", "unos", "unas", "este", "esta", "estos", "estas", "en", "por",
               "para", "cuando", "como", "su", "sus", "de", "del", "al", "se", "hay", "gracias", "durante", "otro",
               "otra", "otros", "otras", "muchos", "muchas", "algunos", "algunas", "cada", "dicho", "dicha"}


def resumir(indice: IndiceCorpus, solicitud: str, documento: int | None = None) -> dict:
    sol = analizar_solicitud_resumen(solicitud)
    doc = documento or sol["documento"]
    tema = sol["tema"]
    base = {"solicitud": solicitud, "subtema": tema, "documento": doc}
    if indice.vacio:
        return {**base, "ok": False, "mensaje": "No hay documentos cargados."}
    if doc is not None and doc not in {d.id for d in indice.docs}:
        return {**base, "ok": False, "mensaje": f"No existe el documento {doc}. Hay {len(indice.docs)} documentos."}

    frag_ids = _seleccionar_fragmentos(indice, tema, doc)
    if not frag_ids:
        return {**base, "ok": False, "mensaje": "No encontré contenido sobre ese subtema en los documentos."}

    # Términos clave (TF-IDF) y temas (LDA)
    clave = indice.terminos_clave(frag_ids, n=8)
    modelo = obtener_temas(indice)
    temas = modelo.temas_dominantes(frag_ids)
    todos = list(range(len(indice.fragmentos)))
    for t in temas:
        t["raices"] = t["palabras"]
        t["palabras"] = [indice._legible(w, todos) for w in t["palabras"]]
    vocab_tema = {w for t in temas for w in t["raices"]} | set(terminos(" ".join(k for k, _ in clave)))

    # Oraciones candidatas
    ids = [k for k, o in enumerate(indice.oraciones) if o.frag_id in frag_ids and contar_palabras(o.texto) >= 6]
    if len(ids) < 2:
        return {**base, "ok": False, "mensaje": "El material de ese subtema no alcanza para un resumen."}
    consulta = (tema + " " + " ".join(k for k, _ in clave)).strip()
    s_rel = indice.sim_oraciones(consulta, ids)
    s_cob = np.array([len(set(terminos(indice.oraciones[k].texto)) & vocab_tema) / (len(vocab_tema) or 1) for k in ids])
    emb = indice.emb_orac[ids] if indice.emb_orac is not None else None
    if emb is not None:
        s_cen = (emb @ emb.mean(axis=0)) / (np.linalg.norm(emb.mean(axis=0)) or 1)
        puntaje = 0.4 * s_rel + 0.3 * s_cob + 0.3 * s_cen
        sim_par = emb @ emb.T
    else:
        puntaje = 0.6 * s_rel + 0.4 * s_cob
        m = indice.m_orac[ids]
        sim_par = (m @ m.T).toarray()

    # MMR hasta llegar al rango de palabras
    elegidas: list[int] = []
    palabras = 0
    restantes = list(range(len(ids)))
    while restantes and palabras < config.RESUMEN_MIN_PALABRAS:
        def mmr(j):
            redund = max((sim_par[j, e] for e in elegidas), default=0.0)
            return config.MMR_LAMBDA * puntaje[j] - (1 - config.MMR_LAMBDA) * redund
        j = max(restantes, key=mmr)
        restantes.remove(j)
        n = contar_palabras(indice.oraciones[ids[j]].texto)
        if palabras + n > config.RESUMEN_MAX_PALABRAS - 8:  # margen para conectores
            continue
        elegidas.append(j)
        palabras += n

    if len(elegidas) < 2:
        return {**base, "ok": False, "mensaje": "El material de ese subtema no alcanza para un resumen de 120 palabras."}

    # Orden de lectura y dos párrafos
    orden = sorted(elegidas, key=lambda j: (indice.fragmentos[indice.oraciones[ids[j]].frag_id].doc_id,
                                            indice.oraciones[ids[j]].frag_id, indice.oraciones[ids[j]].pos))
    oraciones = [indice.oraciones[ids[j]].texto for j in orden]
    corte = _punto_de_corte(oraciones)
    p1, p2 = oraciones[:corte], oraciones[corte:]
    p2[0] = _con_conector(p2[0], CONECTORES_P2[len(solicitud) % len(CONECTORES_P2)])
    resumen = " ".join(p1) + "\n\n" + " ".join(p2)

    resumen_final, metodo = resumen, "extractivo (TF-IDF + LDA + MMR" + (" + BERT)" if emb is not None else ")")

    usados = sorted({indice.oraciones[ids[j]].frag_id for j in elegidas})
    return {
        **base,
        "ok": True,
        "conceptos": [k for k, _ in clave],
        "conceptos_peso": clave,
        "temas_lda": temas,
        "resumen": resumen_final,
        "parrafos": [p for p in resumen_final.split("\n\n") if p.strip()],
        "palabras": contar_palabras(resumen_final),
        "metodo": metodo,
        "pasajes": [{"texto": indice.oraciones[ids[j]].texto,
                     "procedencia": indice.fragmentos[indice.oraciones[ids[j]].frag_id].procedencia(),
                     "puntaje": round(float(puntaje[j]), 4)} for j in orden],
        "fuentes": sorted({indice.fragmentos[f].procedencia() for f in usados}),
        "documentos": sorted({indice.fragmentos[f].archivo for f in usados}),
    }


def _punto_de_corte(oraciones: list[str]) -> int:
    """Divide en dos párrafos lo más balanceados posible (por palabras)."""
    total = sum(contar_palabras(o) for o in oraciones)
    acumulado = 0
    for i, o in enumerate(oraciones[:-1], start=1):
        acumulado += contar_palabras(o)
        if acumulado >= total / 2:
            return i
    return max(1, len(oraciones) - 1)
