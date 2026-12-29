import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("USAR_BERT", "0")          # las pruebas no descargan modelos
os.environ.setdefault("LANGUAGETOOL_MODO", "off")
os.environ.setdefault("DOCS_DIR", str(RAIZ.parent / "documentos"))  # los documentos reales del proyecto
