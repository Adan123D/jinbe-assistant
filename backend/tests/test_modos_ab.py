"""Pruebas de los incisos A y B con los documentos del proyecto (biología marina y mantarrayas)."""
import numpy as np
import pytest

import config
from corpus.indice import IndiceCorpus
from corpus.loader import cargar_documentos
from modo_a.consulta import SIN_INFO, responder
from modo_b.resumen import resumir
from nlp import bow


@pytest.fixture(scope="module")
def idx():
    return IndiceCorpus(cargar_documentos(config.DOCS_DIR))


def test_segmentacion(idx):
    assert len(idx.fragmentos) >= 4
    assert all(f.seccion and f.archivo for f in idx.fragmentos)


def test_bow_propio():
    b = bow.BolsaDePalabras()
    m = b.ajustar_transformar([["a", "b", "a"], ["b", "c"]])
    assert list(b.terminos) == ["a", "b", "c"]
    assert m.tolist() == [[2, 1, 0], [0, 1, 1]]


def test_consulta_con_procedencia(idx):
    r = responder(idx, "¿Qué es la zona eufótica?")
    assert r["encontrado"] and "iluminada" in r["respuesta"] and "biologia_marina.txt" in r["fuentes"][0]["procedencia"]


def test_dato_puntual(idx):
    r = responder(idx, "¿Desde cuándo la mantarraya oceánica está en peligro de extinción?")
    assert r["tipo"] == "fecha" and any("2019" in d for d in r["datos"])


def test_sin_informacion(idx):
    assert responder(idx, "¿Cuántos satélites tiene Júpiter?")["respuesta"] == SIN_INFO


def test_resumen_rango_y_parrafos(idx):
    for sol in ["Resume la importancia de las mantarrayas", "Resume cómo influye la luz en la vida marina"]:
        r = resumir(idx, sol)
        assert r["ok"] and 120 <= r["palabras"] <= 200 and len(r["parrafos"]) >= 2
        assert r["conceptos"] and r["temas_lda"]


def test_resumenes_distintos(idx):
    a = resumir(idx, "Resume la importancia de las mantarrayas")["resumen"]
    b = resumir(idx, "Resume cómo influye la luz en la vida marina")["resumen"]
    assert a != b


def test_ruta_bert_simulada(idx, monkeypatch):
    """Verifica que el código con BERT funcione usando un codificador falso determinista."""
    from nlp import embeddings
    from nlp.texto import terminos

    def falso(textos):
        vs = []
        for t in textos:
            v = np.zeros(64)
            for w in terminos(t):
                v[hash(w) % 64] += 1
            vs.append(v / (np.linalg.norm(v) or 1))
        return np.array(vs)

    monkeypatch.setattr(embeddings, "codificar", falso)
    idx2 = IndiceCorpus(idx.docs)
    assert idx2.emb_orac is not None
    assert responder(idx2, "¿Qué es la zona eufótica?")["pasajes"][0]["bert"] is not None
    assert resumir(idx2, "Resume la importancia de las mantarrayas")["ok"]


def test_definicion_sin_signos(idx):
    """Preguntas de definición escritas o transcritas sin «¿?» ni acentos también se responden."""
    r = responder(idx, "que es una mantarraya")
    assert r["encontrado"] and "mantarraya" in r["respuesta"].lower()
    assert r["diagnostico"]["definicion"]["oraciones_que_lo_definen"] >= 1


def test_restaurar_escritura(idx):
    """Las palabras sin acento se escriben como en el corpus antes de pasarlas a BERT."""
    assert idx.restaurar_escritura("donde hay mantarrayas en mexico") == "donde hay mantarrayas en México"
