"""
Voz a texto (STT) con faster-whisper: gratuito y local (no envía audio a terceros).
El navegador graba en webm/opus con MediaRecorder; faster-whisper lo decodifica con PyAV,
así que no hace falta instalar ffmpeg aparte.

- Modos A y B: se fuerza language="es" (mejor precisión en español).
- Modo C (frase inicial): language=None para que Whisper no "traduzca" al español; la decisión
  de idioma la toma NUESTRO Naive Bayes sobre el texto (Whisper solo se reporta como referencia).
"""
import logging
from threading import Lock

import config

log = logging.getLogger(__name__)
_modelo = None
_bloqueo_modelo = Lock()


def obtener_modelo():
    global _modelo
    with _bloqueo_modelo:
        if _modelo is not None:
            return _modelo
        try:
            from faster_whisper import WhisperModel

            _modelo = WhisperModel(config.WHISPER_MODELO, device=config.WHISPER_DEVICE, compute_type=config.WHISPER_COMPUTE)
            log.info("Whisper cargado: %s", config.WHISPER_MODELO)
        except Exception as e:
            log.warning("faster-whisper no disponible: %s", e)
            raise RuntimeError(f"No se pudo cargar Whisper ({config.WHISPER_MODELO}): {e}") from e
        return _modelo


def disponible() -> bool:
    try:
        return obtener_modelo() is not None
    except RuntimeError:
        return False


def transcribir(audio: bytes, idioma: str | None = "es", sufijo: str = ".webm") -> dict:
    muestras = decodificar_audio(audio)
    modelo = obtener_modelo()
    if idioma is None:
        return _transcribir_frase_inicial(modelo, muestras)
    texto, info, _ = _transcribir(modelo, muestras, idioma)
    return {"texto": texto, "idioma_whisper": info.language, "prob_idioma_whisper": round(info.language_probability, 3),
            "duracion": round(info.duration, 2)}


class AudioInvalido(ValueError):
    pass


def decodificar_audio(datos: bytes):
    import av
    import numpy as np
    from io import BytesIO

    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    bloques = []
    try:
        with av.open(BytesIO(datos)) as archivo:
            if not archivo.streams.audio:
                raise AudioInvalido("La grabación no contiene una pista de audio.")
            for frame in archivo.decode(audio=0):
                frame.pts = None
                bloques.extend(f.to_ndarray().ravel() for f in resampler.resample(frame))
            bloques.extend(f.to_ndarray().ravel() for f in resampler.resample(None))
    except av.FFmpegError as e:
        raise AudioInvalido("No se pudo leer la grabación. Intenta grabarla de nuevo.") from e
    if not bloques:
        raise AudioInvalido("La grabación está vacía.")
    return np.concatenate(bloques)


def _transcribir(modelo, audio, idioma: str):
    """Transcribe con el idioma indicado. Devuelve (texto, info, confianza media por segundo)."""
    segmentos, info = modelo.transcribe(
        audio,
        language=idioma,
        beam_size=5,
        vad_filter=True,
        task="transcribe",
        condition_on_previous_text=False,
        # sin "initial_prompt": no queremos que el modelo corrija o normalice lo dicho
    )
    segmentos = list(segmentos)
    texto = " ".join(s.text.strip() for s in segmentos).strip()
    duracion = sum(s.end - s.start for s in segmentos) or 1e-6
    confianza = sum(s.avg_logprob * (s.end - s.start) for s in segmentos) / duracion if segmentos else -9.0
    return texto, info, confianza


# Si el audio es claramente español se transcribe en español (el Naive Bayes lo rechazará y pedirá
# otra frase, como pide la práctica).
UMBRAL_ESPANOL = 0.85


def _transcribir_frase_inicial(modelo, audio) -> dict:
    """Transcripción de la frase inicial del modo C (inglés o francés).

    Con la detección libre, un estudiante mexicano que dice «Bonjour» con acento puede ser tomado por
    español (o por otro idioma) y transcrito como «bon de our». Como en este paso solo se esperan
    inglés o francés, se transcribe con ambos idiomas y se conserva la versión en la que Whisper
    tiene más confianza (log-probabilidad media). Forzar solo uno no basta: con el idioma equivocado
    Whisper TRADUCE en lugar de transcribir. La decisión final de idioma la sigue tomando el
    Naive Bayes propio sobre el texto."""
    _, _, probs = modelo.detect_language(audio=audio, vad_filter=True)
    p = dict(probs)
    if p.get("es", 0) >= UMBRAL_ESPANOL:
        candidatos = ["es"]
    else:
        candidatos = ["en", "fr"]
    resultados = [(*_transcribir(modelo, audio, idioma), idioma) for idioma in candidatos]
    texto, info, confianza, idioma = max(resultados, key=lambda r: r[2])
    return {"texto": texto, "idioma_whisper": idioma, "prob_idioma_whisper": round(p.get(idioma, 0), 3),
            "duracion": round(info.duration, 2), "confianza_whisper": round(confianza, 3)}
