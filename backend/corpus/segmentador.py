"""
Segmentación del corpus en ~12 fragmentos semánticamente coherentes (sección 1.3 de la práctica).

Estrategia:
  1. Detectar secciones por encabezados (regex en nlp/regex_utils.py).
  2. Dentro de cada sección, agrupar oraciones completas hasta el tamaño objetivo.
     Nunca se parte una oración ni se mezclan secciones distintas.
  3. El tamaño objetivo se adapta a la extensión real: total_palabras / FRAGMENTOS_OBJETIVO,
     acotado entre PALABRAS_MIN_FRAG y PALABRAS_MAX_FRAG.
"""
from dataclasses import dataclass

import config
from corpus.loader import Documento
from nlp.regex_utils import contar_palabras, dividir_oraciones, es_encabezado


@dataclass
class Fragmento:
    id: int
    doc_id: int
    archivo: str
    titulo_doc: str
    seccion: str
    texto: str
    oraciones: list[str]
    palabras: int
    orden: int  # posición dentro del documento (para reordenar resúmenes)

    def procedencia(self) -> str:
        return f'{self.archivo}, sección "{self.seccion}"'


def _secciones(doc: Documento) -> list[tuple[str, str]]:
    secciones, titulo, buffer = [], "Introducción", []
    lineas = doc.texto.split("\n")
    # la primera línea corta y sin punto final se toma como título del documento, no como contenido
    primera = next((i for i, l in enumerate(lineas) if l.strip()), None)
    if primera is not None:
        l0 = lineas[primera].strip()
        if len(l0.split()) <= 14 and not l0.endswith((".", ":", ";", ",")):
            lineas = lineas[primera + 1:]
    for linea in lineas:
        enc = es_encabezado(linea)
        if enc:
            if " ".join(buffer).strip():
                secciones.append((titulo, "\n".join(buffer)))
            titulo, buffer = enc, []
        else:
            buffer.append(linea)
    if " ".join(buffer).strip():
        secciones.append((titulo, "\n".join(buffer)))
    # descarta pies de figura o restos sin contenido (menos de 15 palabras)
    return [(t, x) for t, x in secciones if contar_palabras(x) >= 15]


def segmentar(docs: list[Documento], objetivo: int | None = None) -> list[Fragmento]:
    objetivo = objetivo or config.FRAGMENTOS_OBJETIVO
    total = sum(d.palabras for d in docs) or 1
    tam = max(config.PALABRAS_MIN_FRAG, min(config.PALABRAS_MAX_FRAG, total // objetivo))

    fragmentos: list[Fragmento] = []
    for doc in docs:
        orden = 0
        for seccion, texto in _secciones(doc):
            oraciones = dividir_oraciones(texto)
            grupo, conteo = [], 0
            for i, o in enumerate(oraciones):
                grupo.append(o)
                conteo += contar_palabras(o)
                restante = sum(contar_palabras(x) for x in oraciones[i + 1:])
                # cerrar el fragmento si llegó al tamaño y lo que queda no es un residuo diminuto
                if conteo >= tam and restante >= tam * 0.4:
                    fragmentos.append(_crear(fragmentos, doc, seccion, grupo, orden))
                    orden += 1
                    grupo, conteo = [], 0
            if grupo:
                # residuo pequeño: se une al fragmento anterior de la MISMA sección
                prev = fragmentos[-1] if fragmentos else None
                if prev and prev.doc_id == doc.id and prev.seccion == seccion and conteo < tam * 0.4:
                    prev.oraciones += grupo
                    prev.texto = " ".join(prev.oraciones)
                    prev.palabras = contar_palabras(prev.texto)
                else:
                    fragmentos.append(_crear(fragmentos, doc, seccion, grupo, orden))
                    orden += 1
    return fragmentos


def _crear(existentes, doc, seccion, oraciones, orden) -> Fragmento:
    texto = " ".join(oraciones)
    return Fragmento(
        id=len(existentes),
        doc_id=doc.id,
        archivo=doc.archivo,
        titulo_doc=doc.titulo,
        seccion=seccion,
        texto=texto,
        oraciones=list(oraciones),
        palabras=contar_palabras(texto),
        orden=orden,
    )
