"""
API del asistente de voz (FastAPI). Ejecutar desde backend/:
    uvicorn app:app --reload --port 8000
Documentación interactiva: http://localhost:8000/docs
"""
import base64
import logging

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

import config
from corpus.indice import obtener_indice
from modo_a.consulta import responder
from modo_b.resumen import resumir
from modo_c import gramatica, langid_nb
from modo_c.entrenador import Entrenador, ErrorEntrenador
from nlp import embeddings
from nlp.regex_utils import detectar_intencion
from voz import stt, tts

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
app = FastAPI(title="Asistente de voz PLN · ESCOM", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

entrenador = Entrenador()


# ---------------------------------------------------------------- modelos de entrada
class Consulta(BaseModel):
    pregunta: str


class SolicitudResumen(BaseModel):
    solicitud: str
    documento: int | None = None


class PeticionTTS(BaseModel):
    texto: str
    idioma: str = "es"
    velocidad: str = "+0%"


class Texto(BaseModel):
    texto: str


class Inicio(BaseModel):
    idioma: str


class Respuesta(BaseModel):
    transcripcion: str
    traduccion: str


# ---------------------------------------------------------------- general
@app.on_event("startup")
def precargar() -> None:
    obtener_indice()          # documentos, TF-IDF y BERT
    langid_nb.modelo()        # Naive Bayes de idioma


@app.get("/api/estado")
def estado():
    idx = obtener_indice()
    return {
        "tema": config.TEMA,
        "corpus": idx.resumen_estado(),
        "banco": entrenador.resumen_banco(),
        "componentes": {
            "stt": "faster-whisper (" + config.WHISPER_MODELO + ")",
            "tts": "edge-tts → gTTS → pyttsx3",
            "bert": embeddings.disponible(),
            "corrector": config.CORRECTOR,
        },
    }


@app.post("/api/corpus/recargar")
def recargar():
    from modo_b import resumen as mod_resumen

    mod_resumen._modelo_temas.clear()
    return obtener_indice(recargar=True).resumen_estado()


@app.post("/api/stt/audio")
def transcribir_grabacion(audio: bytes = Body(..., media_type="application/octet-stream"), idioma: str = "es"):
    try:
        return stt.transcribir(audio, None if idioma == "auto" else idioma)
    except stt.AudioInvalido as e:
        raise HTTPException(422, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e


@app.post("/api/stt")
async def voz_a_texto(audio: UploadFile = File(...), idioma: str = Form("es")):
    return transcribir_grabacion(await audio.read(), idioma)


@app.post("/api/tts")
def texto_a_voz(p: PeticionTTS):
    try:
        audio, mime, motor = tts.sintetizar(p.texto, p.idioma, p.velocidad)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    return Response(audio, media_type=mime, headers={"X-Motor-TTS": motor})


# ---------------------------------------------------------------- modo A y B
@app.post("/api/consulta")
def consulta(c: Consulta):
    if not c.pregunta.strip():
        raise HTTPException(400, "La pregunta está vacía.")
    return responder(obtener_indice(), c.pregunta)


@app.post("/api/resumen")
def resumen(s: SolicitudResumen):
    if not s.solicitud.strip() and s.documento is None:
        raise HTTPException(400, "Indica qué quieres resumir.")
    return resumir(obtener_indice(), s.solicitud, s.documento)


# ---------------------------------------------------------------- modo C
@app.post("/api/entrenador/detectar")
def detectar(t: Texto):
    return langid_nb.detectar(t.texto)


@app.post("/api/entrenador/intencion")
def intencion(t: Texto):
    return {"intencion": detectar_intencion(t.texto)}


@app.post("/api/entrenador/iniciar")
def iniciar(i: Inicio):
    try:
        s = entrenador.iniciar(i.idioma)
    except ErrorEntrenador as e:
        raise HTTPException(e.codigo, str(e))
    return entrenador.estado_publico(s.id)


@app.post("/api/entrenador/{sid}/escuchar")
def escuchar(sid: str):
    """Devuelve el audio de la siguiente escucha. NO devuelve el texto de la frase."""
    try:
        e = entrenador.siguiente_escucha(sid)
    except ErrorEntrenador as ex:
        raise HTTPException(ex.codigo, str(ex))
    try:
        audio, mime, motor = tts.sintetizar(e["texto"], e["idioma"], e["velocidad"])
    except RuntimeError as ex:
        entrenador.obtener(sid).escuchas -= 1  # la escucha fallida no cuenta
        raise HTTPException(503, str(ex))
    return {"numero": e["numero"], "maximo": e["maximo"], "restantes": e["restantes"], "lenta": e["lenta"],
            "velocidad": e["velocidad"], "motor": motor, "mime": mime, "audio_b64": base64.b64encode(audio).decode()}


@app.post("/api/entrenador/{sid}/evaluar")
def evaluar(sid: str, r: Respuesta):
    try:
        return entrenador.evaluar(sid, r.transcripcion, r.traduccion)
    except ErrorEntrenador as e:
        raise HTTPException(e.codigo, str(e))


@app.get("/api/languagetool")
def estado_languagetool():
    return {"corrector": config.CORRECTOR, "languagetool_modo": config.LANGUAGETOOL_MODO, "disponible": gramatica.disponible()}
