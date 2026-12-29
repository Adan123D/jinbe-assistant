"""Configuración central. Todo se puede sobreescribir con variables de entorno o un archivo .env."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def _cargar_env() -> None:
    """Lector mínimo de .env (sin dependencias)."""
    ruta = RAIZ / ".env"
    if not ruta.exists():
        return
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        clave, valor = linea.split("=", 1)
        os.environ.setdefault(clave.strip(), valor.strip().strip('"').strip("'"))


_cargar_env()


def _bool(nombre: str, defecto: bool) -> bool:
    return os.getenv(nombre, str(defecto)).lower() in {"1", "true", "si", "sí", "yes"}


# --- Rutas -------------------------------------------------------------------
DOCS_DIR = Path(os.getenv("DOCS_DIR", RAIZ / "documentos"))
DATA_DIR = Path(os.getenv("DATA_DIR", RAIZ / "data"))
BANCO_PATH = DATA_DIR / "banco_frases.json"
LANGID_DIR = DATA_DIR / "langid"
CACHE_DIR = Path(os.getenv("CACHE_DIR", RAIZ / ".cache"))

TEMA = os.getenv("TEMA", "Tema por definir")

# --- Segmentación ------------------------------------------------------------
FRAGMENTOS_OBJETIVO = int(os.getenv("FRAGMENTOS_OBJETIVO", 12))
PALABRAS_MIN_FRAG = 120
PALABRAS_MAX_FRAG = 350

# --- Modo A ------------------------------------------------------------------
TOP_K_FRAGMENTOS = 5
TOP_K_ORACIONES_BERT = 8   # oraciones extra que BERT trae de todo el corpus (recuperación híbrida)
ORACIONES_RESPUESTA = 3
UMBRAL_TFIDF = float(os.getenv("UMBRAL_TFIDF", 0.08))      # similitud mínima pregunta-fragmento
UMBRAL_BERT = float(os.getenv("UMBRAL_BERT", 0.45))        # similitud mínima pregunta-oración
UMBRAL_BERT_ESTRICTO = float(os.getenv("UMBRAL_BERT_ESTRICTO", 0.58))  # si la pregunta nombra algo ausente del corpus
UMBRAL_COBERTURA =float(os.getenv("UMBRAL_COBERTURA", 0.34))  # % de términos de la pregunta presentes en el corpus

# --- Modo B ------------------------------------------------------------------
RESUMEN_MIN_PALABRAS = 120
RESUMEN_MAX_PALABRAS = 200
LDA_TEMAS = int(os.getenv("LDA_TEMAS", 4))
MMR_LAMBDA = 0.7

# --- Modo C ------------------------------------------------------------------
MAX_ESCUCHAS = 3
VELOCIDADES = {1: "+0%", 2: "-30%", 3: "-45%"}   # edge-tts rate por número de escucha
LANGID_UMBRAL = float(os.getenv("LANGID_UMBRAL", 0.85))   # probabilidad mínima para aceptar EN/FR
LANGID_MIN_PALABRAS = 2

# --- Componentes opcionales ---------------------------------------------------
USAR_BERT = _bool("USAR_BERT", True)
MODELO_BERT = os.getenv("MODELO_BERT", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

WHISPER_MODELO = os.getenv("WHISPER_MODELO", "small")       # tiny | base | small | medium
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "int8")

VOCES = {
    "es": os.getenv("VOZ_ES", "es-MX-JorgeNeural"),
    "en": os.getenv("VOZ_EN", "en-US-AndrewNeural"),
    "fr": os.getenv("VOZ_FR", "fr-FR-YvesNeural"),
}

# Corrector ortográfico de apoyo del modo C:
#   "diccionario" (pyspellchecker, sin internet ni Java), "languagetool" u "off"
CORRECTOR = os.getenv("CORRECTOR", "diccionario")
# Solo si CORRECTOR=languagetool: "local" (requiere Java 17+) o "remoto" (API pública con límites)
LANGUAGETOOL_MODO = os.getenv("LANGUAGETOOL_MODO", "local")
