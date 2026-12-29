"""
Inciso C. Orquestación del entrenador auditivo y de traducción.

La sesión vive en el servidor para que la frase original NUNCA llegue al navegador antes de la
evaluación. El servidor también controla el máximo de 3 escuchas: la 1ª a velocidad normal,
la 2ª y 3ª más lentas; una 4ª petición se rechaza.
"""
import json
import random
import time
import uuid
from dataclasses import dataclass, field

import config
from modo_c import consejos, fidelidad, gramatica
from modo_c.alineacion import evaluar_transcripcion


def cargar_banco() -> list[dict]:
    return json.loads(config.BANCO_PATH.read_text(encoding="utf-8"))["frases"]


@dataclass
class Sesion:
    id: str
    frase: dict
    escuchas: int = 0
    cerrada: bool = False
    creada: float = field(default_factory=time.time)


class ErrorEntrenador(Exception):
    def __init__(self, mensaje: str, codigo: int = 400):
        super().__init__(mensaje)
        self.codigo = codigo


class Entrenador:
    def __init__(self, banco: list[dict] | None = None, semilla: int | None = None):
        self.banco = banco or cargar_banco()
        self.sesiones: dict[str, Sesion] = {}
        self.rng = random.Random(semilla)
        self.ultimas: dict[str, list[str]] = {"en": [], "fr": []}

    def resumen_banco(self) -> dict:
        return {i: sum(1 for f in self.banco if f["idioma"] == i) for i in ("en", "fr")}

    def iniciar(self, idioma: str, frase_id: str | None = None) -> Sesion:
        if idioma not in {"en", "fr"}:
            raise ErrorEntrenador("El idioma debe ser 'en' o 'fr'.")
        candidatas = [f for f in self.banco if f["idioma"] == idioma]
        if frase_id:  # solo para pruebas reproducibles
            candidatas = [f for f in candidatas if f["id"] == frase_id] or candidatas
        else:
            # evita repetir las últimas 3 frases
            nuevas = [f for f in candidatas if f["id"] not in self.ultimas[idioma][-3:]]
            candidatas = nuevas or candidatas
        frase = self.rng.choice(candidatas)
        self.ultimas[idioma].append(frase["id"])
        sesion = Sesion(id=uuid.uuid4().hex[:12], frase=frase)
        self.sesiones[sesion.id] = sesion
        self._limpiar()
        return sesion

    def obtener(self, sid: str) -> Sesion:
        s = self.sesiones.get(sid)
        if s is None:
            raise ErrorEntrenador("Sesión no encontrada. Inicia un nuevo ejercicio.", 404)
        return s

    def siguiente_escucha(self, sid: str) -> dict:
        s = self.obtener(sid)
        if s.cerrada:
            raise ErrorEntrenador("La escucha ya se cerró para este ejercicio.", 409)
        if s.escuchas >= config.MAX_ESCUCHAS:
            s.cerrada = True
            raise ErrorEntrenador("Máximo de 3 escuchas alcanzado. Escribe y traduce la frase.", 409)
        s.escuchas += 1
        return {
            "numero": s.escuchas,
            "maximo": config.MAX_ESCUCHAS,
            "restantes": config.MAX_ESCUCHAS - s.escuchas,
            "lenta": s.escuchas > 1,
            "velocidad": config.VELOCIDADES[s.escuchas],
            "texto": s.frase["frase"],  # solo para el TTS del servidor; la API no lo devuelve
            "idioma": s.frase["idioma"],
        }

    def estado_publico(self, sid: str) -> dict:
        s = self.obtener(sid)
        return {"sesion": s.id, "idioma": s.frase["idioma"], "nivel": s.frase["nivel"], "tema": s.frase["tema"],
                "escuchas": s.escuchas, "maximo": config.MAX_ESCUCHAS, "cerrada": s.cerrada}

    def evaluar(self, sid: str, transcripcion: str, traduccion: str) -> dict:
        s = self.obtener(sid)
        if s.escuchas == 0:
            raise ErrorEntrenador("Primero escucha la frase al menos una vez.")
        s.cerrada = True
        f = s.frase
        trans = evaluar_transcripcion(f["frase"], transcripcion)
        errores = consejos.clasificar_errores(f["idioma"], trans["alineacion"], trans["referencia_normalizada"])
        lt = gramatica.revisar(transcripcion, f["idioma"], referencia=f["frase"])
        trad = fidelidad.evaluar_traduccion(f, traduccion)
        guia = consejos.generar_consejos(f, errores, trans, trad, s.escuchas)
        resultado = {
            "original": f["frase"],
            "idioma": f["idioma"],
            "nivel": f["nivel"],
            "tema": f["tema"],
            "regla": f.get("regla"),
            "escuchas_usadas": s.escuchas,
            "intento": transcripcion,
            "traduccion_alumno": traduccion,
            # (i) fidelidad textual de la transcripción
            "transcripcion": trans,
            # (ii) errores ortográficos y gramaticales
            "errores": errores,
            "languagetool": lt,
            # (iii) fidelidad semántica de la traducción
            "traduccion": trad,
            # (iv) recomendación vinculada con los errores
            "consejos": guia,
        }
        del self.sesiones[sid]
        return resultado

    def _limpiar(self, ttl: int = 3600) -> None:
        ahora = time.time()
        for sid in [k for k, v in self.sesiones.items() if ahora - v.creada > ttl]:
            del self.sesiones[sid]
