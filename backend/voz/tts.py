"""
Texto a voz (TTS). Todas las opciones son gratuitas:

  1. edge-tts  (principal) voces neuronales es-MX, en-US y fr-FR; velocidad con rate="-30%".
  2. gTTS      (respaldo)  voces de Google Translate; solo tiene modo normal y slow=True.
  3. pyttsx3   (respaldo sin internet) voces del sistema operativo; velocidad en palabras/min.

Los audios se guardan en caché (.cache/tts) para no regenerarlos en cada escucha.
"""
import asyncio
import hashlib
import logging
import tempfile
from pathlib import Path

import config

log = logging.getLogger(__name__)
CACHE = config.CACHE_DIR / "tts"
GTTS_LANG = {"es": ("es", "com.mx"), "en": ("en", "us"), "fr": ("fr", "fr")}


def _clave(texto: str, idioma: str, velocidad: str) -> Path:
    # la voz forma parte de la clave: al cambiar de voz no se reutilizan audios viejos
    h = hashlib.sha1(f"{config.VOCES.get(idioma)}|{idioma}|{velocidad}|{texto}".encode()).hexdigest()[:20]
    return CACHE / f"{h}.mp3"


async def _edge(texto: str, voz: str, velocidad: str, ruta: Path) -> None:
    import edge_tts

    await edge_tts.Communicate(texto, voz, rate=velocidad).save(str(ruta))


def _gtts(texto: str, idioma: str, velocidad: str, ruta: Path) -> None:
    from gtts import gTTS

    lang, tld = GTTS_LANG[idioma]
    lenta = velocidad.startswith("-") and velocidad != "-0%"
    gTTS(texto, lang=lang, tld=tld, slow=lenta).save(str(ruta))


def _pyttsx3(texto: str, idioma: str, velocidad: str, ruta: Path) -> str:
    import pyttsx3

    motor = pyttsx3.init()
    pct = int(velocidad.replace("%", "") or 0)
    motor.setProperty("rate", int(175 * (1 + pct / 100)))
    for v in motor.getProperty("voices"):
        langs = " ".join(str(x) for x in (getattr(v, "languages", []) or [])) + " " + (v.id or "")
        if idioma in langs.lower():
            motor.setProperty("voice", v.id)
            break
    wav = ruta.with_suffix(".wav")
    motor.save_to_file(texto, str(wav))
    motor.runAndWait()
    return "audio/wav"


def sintetizar(texto: str, idioma: str = "es", velocidad: str = "+0%") -> tuple[bytes, str, str]:
    """Devuelve (audio, mime, motor). Lanza RuntimeError si ningún motor funciona."""
    CACHE.mkdir(parents=True, exist_ok=True)
    ruta = _clave(texto, idioma, velocidad)
    if ruta.exists() and ruta.stat().st_size > 0:
        return ruta.read_bytes(), "audio/mpeg", "cache"
    errores = []
    try:
        asyncio.run(_edge(texto, config.VOCES[idioma], velocidad, ruta))
        return ruta.read_bytes(), "audio/mpeg", "edge-tts"
    except RuntimeError as e:
        if "asyncio.run() cannot be called" in str(e):
            # dentro de un loop activo (FastAPI): se corre en un hilo aparte
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(1) as ex:
                ex.submit(lambda: asyncio.run(_edge(texto, config.VOCES[idioma], velocidad, ruta))).result()
            return ruta.read_bytes(), "audio/mpeg", "edge-tts"
        errores.append(f"edge-tts: {e}")
    except Exception as e:
        errores.append(f"edge-tts: {e}")
    try:
        _gtts(texto, idioma, velocidad, ruta)
        return ruta.read_bytes(), "audio/mpeg", "gTTS"
    except Exception as e:
        errores.append(f"gTTS: {e}")
    try:
        with tempfile.TemporaryDirectory() as d:
            mime = _pyttsx3(texto, idioma, velocidad, Path(d) / "a.wav")
            return (Path(d) / "a.wav").read_bytes(), mime, "pyttsx3"
    except Exception as e:
        errores.append(f"pyttsx3: {e}")
    ruta.unlink(missing_ok=True)
    raise RuntimeError("Ningún motor TTS disponible. " + " | ".join(errores))
