"""
Inciso A. Consultas sobre documentos.

Pipeline:
  1. TF-IDF  -> top-k fragmentos más parecidos a la pregunta (recuperación).
  2. BERT    -> reordena las oraciones de esos fragmentos por similitud semántica con la pregunta.
               (sin BERT: se usa la similitud TF-IDF por oración).
  3. Regla de "no sé": si la similitud es baja o los términos de la pregunta no existen en el
     corpus, se responde que no hay información suficiente (no se inventa).
  3b. Definiciones («¿qué es una mantarraya?»): una regex extrae el término a definir y se buscan
               las oraciones que lo nombran y lo definen («las mantarrayas son…»). Si el corpus las
               tiene, se responde con ellas aunque BERT dé una similitud baja (las preguntas cortas
               de definición se parecen poco, como vector, a oraciones largas).
  4. Regex   -> si la pregunta pide un dato puntual (fecha, cantidad, persona, lugar) se extrae
               de las oraciones elegidas y se muestra destacado.
  5. Respuesta = oraciones elegidas en orden de lectura + procedencia (archivo y sección).
"""
import numpy as np

import config
from corpus.indice import IndiceCorpus
from nlp import embeddings
from nlp.regex_utils import (RE_CONTINUACION, bono_marcadores, extraer_datos, normalizar_pregunta,
                              patron_definicion, sujeto_definicion, tipo_pregunta)
from nlp.texto import normalizar, terminos

SIN_INFO = "No dispongo de información suficiente en los documentos para responder esa pregunta."


def responder(indice: IndiceCorpus, pregunta: str) -> dict:
    pregunta = pregunta.strip()
    base = {"pregunta": pregunta, "tipo": tipo_pregunta(pregunta), "fuentes": [], "pasajes": [], "datos": []}
    if indice.vacio:
        return {**base, "respuesta": "No hay documentos cargados. Agrega archivos en la carpeta documentos/.",
                "encontrado": False, "diagnostico": {}}

    # 1. Recuperación TF-IDF
    sim_frag = indice.sim_fragmentos(pregunta)
    top = [int(i) for i in np.argsort(sim_frag)[::-1][: config.TOP_K_FRAGMENTOS] if sim_frag[i] > 0]
    cobertura = indice.cobertura(pregunta)

    # Pregunta de definición: término a definir y oraciones del corpus que lo nombran / lo definen
    sujeto = sujeto_definicion(pregunta)
    raices_sujeto = terminos(sujeto) if sujeto else []
    re_def = patron_definicion(raices_sujeto)
    nombran, definen = set(), set()
    if raices_sujeto:
        for k, o in enumerate(indice.oraciones):
            t_orac = set(terminos(o.texto))
            if all(r in t_orac for r in raices_sujeto):
                nombran.add(k)
                sig = indice.oraciones[k + 1] if k + 1 < len(indice.oraciones) else None
                explica_sig = sig is not None and sig.frag_id == o.frag_id and RE_CONTINUACION.match(sig.texto)
                if (re_def and re_def.search(normalizar(o.texto))) or explica_sig:
                    definen.add(k)

    # 2. Puntuación de oraciones candidatas
    ids_orac = [k for k, o in enumerate(indice.oraciones) if o.frag_id in top]
    # Recuperación híbrida: BERT también busca en todo el corpus y suma sus mejores oraciones,
    # para no perder un dato cuando la pregunta usa palabras distintas a las del documento.
    bert_todas = None
    if indice.emb_orac is not None:
        q = embeddings.codificar([normalizar_pregunta(indice.restaurar_escritura(pregunta))])
        bert_todas = embeddings.coseno(q, indice.emb_orac)[0]
        extra = [int(k) for k in np.argsort(bert_todas)[::-1][: config.TOP_K_ORACIONES_BERT]]
        ids_orac = sorted(set(ids_orac) | set(extra))
    if definen:
        # el corpus define el término: solo interesan las oraciones que lo nombran
        ids_orac = sorted(nombran)
    elif nombran:
        ids_orac = sorted(set(ids_orac) | nombran)
    if raices_sujeto:
        # descarta oraciones que no comparten ningún término con lo que se quiere definir
        relacionadas = [k for k in ids_orac if set(terminos(indice.oraciones[k].texto)) & set(raices_sujeto)]
        ids_orac = relacionadas or ids_orac
    candidatos = []
    if ids_orac:
        s_tfidf = indice.sim_oraciones(pregunta, ids_orac)
        s_bert = None if bert_todas is None else bert_todas[ids_orac]
        for j, k in enumerate(ids_orac):
            o = indice.oraciones[k]
            frag_score = float(sim_frag[o.frag_id])
            if s_bert is not None:
                score = 0.6 * float(s_bert[j]) + 0.25 * float(s_tfidf[j]) + 0.15 * frag_score
            else:
                score = 0.7 * float(s_tfidf[j]) + 0.3 * frag_score
            score += bono_marcadores(pregunta, o.texto)
            if k in definen:
                score += 0.25
            elif k in nombran:
                score += 0.1
            candidatos.append({"k": k, "score": score, "tfidf": float(s_tfidf[j]),
                               "bert": None if s_bert is None else float(s_bert[j])})
    candidatos.sort(key=lambda c: c["score"], reverse=True)

    mejor_frag = float(sim_frag.max()) if len(sim_frag) else 0.0
    mejor_bert = max((c["bert"] for c in candidatos if c["bert"] is not None), default=None)
    desconocidos = indice.terminos_desconocidos(pregunta)
    comparte_terminos = bool(candidatos) and candidatos[0]["tfidf"] > 0
    diagnostico = {"max_tfidf_fragmento": round(mejor_frag, 4), "max_bert_oracion": None if mejor_bert is None else round(mejor_bert, 4),
                   "cobertura_terminos": round(cobertura, 3), "terminos_desconocidos": desconocidos,
                   "umbrales": {"tfidf": config.UMBRAL_TFIDF, "bert": config.UMBRAL_BERT, "bert_estricto": config.UMBRAL_BERT_ESTRICTO,
                                "cobertura": config.UMBRAL_COBERTURA}}

    # 3. ¿Hay información suficiente?
    if mejor_bert is not None:
        # con BERT se aceptan reformulaciones con palabras que no están en el corpus.
        # Si la pregunta menciona algo que el corpus nunca nombra (p. ej. «tortuga») o la mejor
        # oración no comparte ningún término con la pregunta, se exige una similitud más alta:
        # BERT solo dice que el tema «se parece», no que el dato esté en el documento.
        umbral = config.UMBRAL_BERT_ESTRICTO if (desconocidos or not comparte_terminos) else config.UMBRAL_BERT
        hay_info = mejor_bert >= umbral and mejor_frag >= config.UMBRAL_TFIDF / 2
        diagnostico["umbral_bert_aplicado"] = umbral
        diagnostico["umbral_tfidf_aplicado"] = config.UMBRAL_TFIDF / 2
        diagnostico["comparte_terminos"] = comparte_terminos
    else:
        hay_info = mejor_frag >= config.UMBRAL_TFIDF and cobertura >= config.UMBRAL_COBERTURA
    if sujeto:
        diagnostico["definicion"] = {"sujeto": sujeto, "oraciones_que_lo_nombran": len(nombran),
                                     "oraciones_que_lo_definen": len(definen)}
        # el corpus define explícitamente el término -> hay información aunque BERT dé similitud baja
        if definen and not desconocidos:
            hay_info = True
    if not candidatos or not hay_info:
        return {**base, "respuesta": SIN_INFO, "encontrado": False, "diagnostico": diagnostico}

    # 4. Selección: mejor oración + las que tengan al menos 75 % de su puntaje (máx. N), sin repetir.
    #    Si se pide un dato puntual (cuánto, cuándo, quién, dónde) se responde con la mejor oración
    #    y solo se agrega otra si está prácticamente empatada, para no mezclar datos distintos
    #    (p. ej. responder el tamaño cuando se preguntó el peso).
    puntual = base["tipo"] != "general"
    corte = candidatos[0]["score"] * (0.95 if puntual else 0.75)
    maximo = 2 if puntual else config.ORACIONES_RESPUESTA
    elegidas = [c for c in candidatos if c["score"] >= corte][:maximo]
    elegidas.sort(key=lambda c: (indice.oraciones[c["k"]].frag_id, indice.oraciones[c["k"]].pos))
    # si una oración elegida termina en el término y la siguiente lo explica («… osmorregulación.
    # Estos son capaces de …»), se agrega la siguiente para que la respuesta quede completa
    if nombran:
        for c in list(elegidas):
            sig = c["k"] + 1
            if (sig < len(indice.oraciones) and indice.oraciones[sig].frag_id == indice.oraciones[c["k"]].frag_id
                    and RE_CONTINUACION.match(indice.oraciones[sig].texto) and all(e["k"] != sig for e in elegidas)
                    and not (re_def and re_def.search(normalizar(indice.oraciones[c["k"]].texto)))):
                elegidas.append({"k": sig, "score": c["score"], "tfidf": 0.0, "bert": None})
        elegidas.sort(key=lambda c: (indice.oraciones[c["k"]].frag_id, indice.oraciones[c["k"]].pos))
    oraciones = [indice.oraciones[c["k"]].texto for c in elegidas]
    respuesta = " ".join(oraciones)

    datos = extraer_datos(respuesta, base["tipo"]) if base["tipo"] != "general" else []

    frag_usados = []
    for c in elegidas:
        fid = indice.oraciones[c["k"]].frag_id
        if fid not in frag_usados:
            frag_usados.append(fid)
    fuentes = [{"archivo": indice.fragmentos[f].archivo, "titulo": indice.fragmentos[f].titulo_doc,
                "seccion": indice.fragmentos[f].seccion, "procedencia": indice.fragmentos[f].procedencia(),
                "similitud_tfidf": round(float(sim_frag[f]), 4)} for f in frag_usados]
    pasajes = [{"texto": indice.oraciones[c["k"]].texto, "puntaje": round(c["score"], 4),
                "tfidf": round(c["tfidf"], 4), "bert": None if c["bert"] is None else round(c["bert"], 4),
                "procedencia": indice.fragmentos[indice.oraciones[c["k"]].frag_id].procedencia()} for c in elegidas]

    return {**base, "respuesta": respuesta, "encontrado": True,
            "datos": datos, "fuentes": fuentes, "pasajes": pasajes, "diagnostico": diagnostico}
