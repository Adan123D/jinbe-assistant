"""Pruebas mínimas del inciso C (sección 5.2) y del Anexo 7."""
import pytest

from modo_c.alineacion import evaluar_transcripcion, levenshtein, matriz_levenshtein
from modo_c.entrenador import Entrenador, ErrorEntrenador
from modo_c.langid_nb import detectar
from nlp.regex_utils import contar_palabras


@pytest.fixture
def ent():
    return Entrenador(semilla=7)


def evaluar(ent, idioma, fid, t, tr):
    s = ent.iniciar(idioma, fid)
    ent.siguiente_escucha(s.id)
    return ent.evaluar(s.id, t, tr)


def test_banco_cumple_requisitos(ent):
    assert ent.resumen_banco() == {"en": 10, "fr": 10}
    for f in ent.banco:
        assert 6 <= contar_palabras(f["frase"]) <= 15, f["id"]
        assert f["traducciones"] and f["unidades"] and f["nivel"] in {"A1", "A2"}


def test_anexo_levenshtein():
    assert levenshtein("une", "un") == 1
    assert matriz_levenshtein("une", "un")[-1][-1] == 1


def test_anexo_wer_ejemplo():
    r = evaluar_transcripcion("She goes to school every day.", "She go to school every day.")
    assert r["wer"] == 16.7 and r["fidelidad_palabras"] == 83.3 and r["sustituciones"] == 1


@pytest.mark.parametrize("texto,idioma", [
    ("I study English every morning.", "en"), ("Bonjour, je suis étudiant au Mexique.", "fr"),
    ("where is the library", "en"), ("où est la bibliothèque", "fr")])
def test_deteccion(texto, idioma):
    assert detectar(texto)["idioma"] == idioma


def test_deteccion_ambigua_y_espanol():
    assert detectar("Hello")["estado"] == "ambiguo"            # demasiado corta
    assert detectar("OK merci")["estado"] == "ambiguo"         # mezcla
    assert detectar("Hola, ¿cómo estás hoy?")["estado"] == "espanol"


def test_escuchas_maximo_tres(ent):
    s = ent.iniciar("en")
    vel = [ent.siguiente_escucha(s.id)["velocidad"] for _ in range(3)]
    assert vel[0] == "+0%" and vel[1] != "+0%" and vel[2] != "+0%"
    with pytest.raises(ErrorEntrenador):
        ent.siguiente_escucha(s.id)


def test_transcripcion_correcta(ent):
    r = evaluar(ent, "en", "en04", "There are three books on the table.", "Hay tres libros en la mesa.")
    assert r["transcripcion"]["exacta"] and r["traduccion"]["fidelidad"] == 100


def test_tercera_persona(ent):
    r = evaluar(ent, "en", "en01", "She go to school every day.", "Ella va a la escuela todos los días.")
    assert r["errores"][0]["tipo"] == "presente_simple_3ra"
    assert r["traduccion"]["fidelidad"] == 100   # comprende aunque transcriba mal


def test_error_ortografico(ent):
    r = evaluar(ent, "en", "en10", "He never drinks cofee in the morning.", "Él nunca toma café en la mañana.")
    assert r["errores"][0]["tipo"] == "ortografia"


def test_genero_frances(ent):
    r = evaluar(ent, "fr", "fr01", "Je mange un pomme chaque matin.", "Como una manzana cada mañana.")
    assert r["errores"][0]["tipo"] == "genero_articulos" and r["transcripcion"]["fidelidad_palabras"] == 83.3


def test_falta_concordancia(ent):
    r = evaluar(ent, "fr", "fr02", "Les filles sont content de voir leurs amis.", "Las niñas están contentas de ver a sus amigos.")
    assert any(e["tipo"] == "concordancia" for e in r["errores"])


def test_negacion_frances(ent):
    r = evaluar(ent, "fr", "fr03", "Je parle pas bien anglais.", "No hablo bien inglés.")
    assert r["errores"][0]["tipo"] == "negacion_ne_pas"


def test_traduccion_imprecisa(ent):
    r = evaluar(ent, "fr", "fr05", "Elle prend le bus tous les matins.", "Ella toma el autobús todos los fines de semana.")
    assert r["traduccion"]["unidades_conservadas"] == 3 and r["traduccion"]["fidelidad"] < 100


def test_equivalencias_aceptadas(ent):
    # sujeto omitido y sinónimo regional (camión) siguen siendo traducción fiel
    r = evaluar(ent, "fr", "fr05", "Elle prend le bus tous les matins.", "Toma el camión cada mañana.")
    assert r["traduccion"]["fidelidad"] == 100


def test_alteraciones_de_sentido(ent):
    r = evaluar(ent, "en", "en10", "He never drinks coffee in the morning.", "Él siempre toma café en la mañana.")
    assert r["traduccion"]["alteraciones"]
    r = evaluar(ent, "en", "en04", "There are three books on the table.", "Hay dos libros en la mesa.")
    assert any("Cantidad" in a for a in r["traduccion"]["alteraciones"])


def test_consejos_distintos(ent):
    a = evaluar(ent, "en", "en01", "She go to school every day.", "Ella va a la escuela todos los días.")["consejos"]["principal"]
    b = evaluar(ent, "fr", "fr01", "Je mange un pomme chaque matin.", "Como una manzana cada mañana.")["consejos"]["principal"]
    c = evaluar(ent, "en", "en04", "There are three books on the table.", "Hay tres libros en la mesa.")["consejos"]["principal"]
    assert len({a, b, c}) == 3


def test_frase_no_se_revela_antes(ent):
    s = ent.iniciar("fr")
    assert "frase" not in ent.estado_publico(s.id)
