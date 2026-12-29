"""Validación de los patrones regex del equipo (requisito: el patrón y su validación son propios)."""
from nlp import regex_utils as R


def test_oraciones_respeta_abreviaturas():
    assert R.dividir_oraciones("El Dr. Pérez llegó. Ver Fig. 3 abajo. Fin.") == ["El Dr. Pérez llegó.", "Ver Fig. 3 abajo.", "Fin."]


def test_encabezados():
    assert R.es_encabezado("2.1 Ciclo del agua") == "Ciclo del agua"
    assert R.es_encabezado("INTRODUCCIÓN") == "Introducción"
    assert R.es_encabezado("Esta es una oración normal.") is None


def test_limpieza_pdf():
    assert "fotosíntesis" in R.limpiar_texto_pdf("fotosín-\ntesis\n12\n")
    assert R.quitar_bibliografia("Texto útil.\nReferencias\nAutor, 2020.") == "Texto útil."


def test_tipo_pregunta_y_datos():
    assert R.tipo_pregunta("¿En qué año ocurrió?") == "fecha"
    assert R.tipo_pregunta("¿Cuántas especies hay?") == "cantidad"
    assert R.tipo_pregunta("¿Quién lo propuso?") == "persona"
    assert R.extraer_datos("cerca del 75 % de los cultivos", "cantidad") == ["75 %"]
    assert R.extraer_datos("publicado en 1859", "fecha") == ["en 1859"]


def test_solicitud_resumen():
    s = R.analizar_solicitud_resumen("Resume la importancia de las mantarrayas")
    assert s["tema"] == "importancia de las mantarrayas" and s["es_resumen"]
    assert R.analizar_solicitud_resumen("hazme un resumen del documento 2")["documento"] == 2


def test_intencion_y_normalizacion():
    assert R.detectar_intencion("repítela por favor") == "repetir"
    assert R.detectar_intencion("ya quiero escribirla") == "escribir"
    assert R.normalizar_transcripcion("Je mange UNE pomme, l’école!") == "je mange une pomme l'école"
    assert R.contar_palabras("Il y a deux chats noirs dans le jardin.") == 9


def test_definicion_y_pregunta_normalizada():
    assert R.sujeto_definicion("que es una mantarraya") == "mantarraya"
    assert R.sujeto_definicion("¿Qué son las mantarrayas?") == "mantarrayas"
    assert R.sujeto_definicion("define osmorregulación") == "osmorregulación"
    assert R.sujeto_definicion("¿Cuánto pesa una mantarraya?") is None
    patron = R.patron_definicion(["mantarray"])
    assert patron.search("las mantarrayas son miembros de la familia mobulidae")
    assert not patron.search("la boca de las mantarrayas esta ubicada en la region ventral")
    assert R.normalizar_pregunta("que es una mantarraya") == "¿Qué es una mantarraya?"
    assert R.normalizar_pregunta("por que es importante") == "¿Por qué es importante?"
