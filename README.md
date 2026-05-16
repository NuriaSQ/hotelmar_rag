# hotelmar_rag

Asistente RAG para HotelMar usando Gradio, LangChain, Chroma y Ollama.

## Requisitos

- Python 3.11 o 3.12
- Ollama instalado y en ejecucion
- Modelo local `llama3.2`

## Instalacion en Windows PowerShell

Desde la carpeta del proyecto:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell no permite activar el entorno virtual, ejecuta:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Preparar Ollama

Instala Ollama y descarga el modelo:

```powershell
ollama pull llama3.2
```

Comprueba que Ollama esta funcionando:

```powershell
ollama list
```

## Ejecutar la app

Con el entorno virtual activado:

```powershell
python app.py
```

Gradio mostrara una URL local, normalmente:

```text
http://127.0.0.1:7860
```

La base vectorial `chroma_db` se genera automaticamente al arrancar la app a partir de los archivos Markdown de `data/`.
