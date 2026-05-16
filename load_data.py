import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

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

# Dividir en chunks
def split_documents(docs):
    splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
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