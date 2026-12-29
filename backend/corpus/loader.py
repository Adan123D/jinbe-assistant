"""Carga de documentos PDF, DOCX y TXT/MD desde la carpeta documentos/."""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from nlp.regex_utils import contar_palabras, limpiar_texto_pdf, quitar_bibliografia

log = logging.getLogger(__name__)
EXTENSIONES = {".pdf", ".docx", ".txt", ".md"}


@dataclass
class Documento:
    id: int
    archivo: str
    titulo: str
    procedencia: str
    texto: str
    palabras: int = 0
    meta: dict = field(default_factory=dict)


def _leer_pdf(ruta: Path) -> str:
    from pypdf import PdfReader

    lector = PdfReader(str(ruta))
    return "\n".join((p.extract_text() or "") for p in lector.pages)


def _leer_docx(ruta: Path) -> str:
    import docx

    d = docx.Document(str(ruta))
    lineas = []
    for p in d.paragraphs:
        texto = p.text.strip()
        if not texto:
            continue
        # los estilos "Heading"/"Título" se marcan como encabezados para el segmentador
        if p.style is not None and p.style.name.lower().startswith(("heading", "título", "titulo")):
            lineas.append(f"# {texto}")
        else:
            lineas.append(texto)
    return "\n\n".join(lineas)


def leer_archivo(ruta: Path) -> str:
    ext = ruta.suffix.lower()
    if ext == ".pdf":
        crudo = _leer_pdf(ruta)
    elif ext == ".docx":
        crudo = _leer_docx(ruta)
    else:
        crudo = ruta.read_text(encoding="utf-8", errors="ignore")
    return quitar_bibliografia(limpiar_texto_pdf(crudo))


def cargar_fuentes(carpeta: Path) -> dict:
    ruta = carpeta / "fuentes.json"
    if ruta.exists():
        try:
            return json.loads(ruta.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            log.error("fuentes.json inválido: %s", e)
    return {}


def cargar_documentos(carpeta: Path) -> list[Documento]:
    carpeta = Path(carpeta)
    if not carpeta.exists():
        return []
    fuentes = cargar_fuentes(carpeta)
    archivos = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES and p.name.lower() != "readme.md")
    docs = []
    for i, ruta in enumerate(archivos, start=1):
        try:
            texto = leer_archivo(ruta)
        except Exception as e:
            log.error("No se pudo leer %s: %s", ruta.name, e)
            continue
        meta = fuentes.get(ruta.name, {})
        primera = next((l.strip() for l in texto.split("\n") if l.strip()), "")
        titulo_auto = primera if 0 < len(primera.split()) <= 14 and not primera.endswith(".") else ""
        docs.append(
            Documento(
                id=i,
                archivo=ruta.name,
                titulo=meta.get("titulo") or titulo_auto or ruta.stem.replace("_", " ").capitalize(),
                procedencia=meta.get("procedencia", "Sin procedencia registrada en fuentes.json"),
                texto=texto,
                palabras=contar_palabras(texto),
                meta=meta,
            )
        )
    return docs
