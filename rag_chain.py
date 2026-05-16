import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

DB_NAME = "chroma_db"
DATA_PATH = "data"

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Cargar documentos (.md + .txt)
def load_documents():
    loader_md = DirectoryLoader(
        DATA_PATH,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    loader_txt = DirectoryLoader(
        DATA_PATH,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    docs = loader_md.load() + loader_txt.load()

    for doc in docs:
        doc.metadata["source"] = "hotel_data"

    return docs

# Dividir en chunks (más pequeños = más rápido)
def split_documents(docs):
    splitter = CharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )
    return splitter.split_documents(docs)

# Crear DB (solo si no existe)
def create_vector_db():
    docs = load_documents()
    chunks = split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_NAME
    )

    print("Vector DB creada")
    return vectorstore

# Cargar o crear DB
def load_or_create_db():
    if os.path.exists(DB_NAME):
        print("Cargando DB existente...")
        return Chroma(
            persist_directory=DB_NAME,
            embedding_function=embeddings
        )
    else:
        print("Creando DB...")
        return create_vector_db()


# Modelo (puedes cambiar a llama3.2:1b si quieres más velocidad)
MODEL = "llama3.2"

vectorstore = load_or_create_db()

# Retriever reducido (k=2)
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

# Modelo Ollama
llm = OllamaLLM(model=MODEL)

# Historial interno (no afecta a Gradio)
chat_history = []

def build_prompt(context, question):
    return f"""
Eres el asistente oficial del HotelMar.

Responde SOLO con información del hotel.
Si la pregunta incluye una fecha o un mes, usa SIEMPRE la información del archivo de disponibilidad.
Si no encuentras datos exactos, responde de forma amable indicando la disponibilidad general del mes.
Nunca inventes fechas ni disponibilidad concreta.


Contexto:
{context}

Pregunta:
{question}

Respuesta:
"""

def retrieve_docs(query):
    docs = retriever.invoke(query)
    return [doc.page_content for doc in docs]

def ask(question):
    global chat_history

    docs = retrieve_docs(question)
    context = "\n\n".join(docs)

    prompt = build_prompt(context, question)

    response = llm.invoke(prompt)

    # Filtro anti-alucinaciones mejorado
    if not docs:
        return (
            "Ahora mismo no tengo datos internos sobre esa información, "
            "pero puedo ayudarte igualmente. ¿Quieres que te explique cómo reservar, "
            "o prefieres información general del hotel?"
        )

    if "no tengo información" in response.lower():
        return (
            "Parece que esa información no está en el sistema del hotel. "
            "Si quieres, puedo darte detalles sobre servicios, horarios, normas "
            "o ayudarte con otra consulta."
        )

    chat_history.append({
        "user": question,
        "assistant": response
    })

    return response
