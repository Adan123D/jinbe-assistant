# Jinbe · Asistente de voz

En este proyecto académico de equipo colaboré en los módulos de procesamiento de lenguaje natural en Python. Esta copia se centra en la parte técnica del asistente y prescinde de la interfaz web.

| Función | Método |
|---|---|
| Consultar documentos | TF-IDF y MiniLM multilingüe para seleccionar oraciones con su archivo y sección de origen |
| Resumir | Selección de oraciones por tema y relevancia, con penalización de repeticiones |
| Practicar idiomas | Naive Bayes para identificar el idioma y distancia de Levenshtein para evaluar la transcripción |

En las pruebas originales se procesaron dos documentos con 32 fragmentos y 324 oraciones. Los textos de terceros se excluyeron de esta copia.

## Ejecución local

Usa Python 3.12 en un entorno virtual. Crea una carpeta `documentos` junto a `backend` y agrega documentos propios en TXT, MD, DOCX o PDF. Desde la raíz del proyecto ejecuta lo siguiente.

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

La primera ejecución puede descargar modelos de reconocimiento de voz y similitud semántica. Las funciones de síntesis de voz pueden enviar texto a servicios externos. Utiliza contenido de prueba sin datos personales. Algunas pruebas dependen del material original o de modelos instalados.
