from langchain_ollama import OllamaLLM
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain

from load_data import create_vector_db

MODEL = "llama3.2"

#Crear Vector DB
vectorstore = create_vector_db()

#Model LLm
llm = OllamaLLM(model=MODEL)

#Memòria en quant a la conversació
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

#Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

#Cadena Rag
conversation_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory
)

print("RAG listo 🚀")


#Chat
def ask(question):
    result = conversation_chain.invoke({
        "question": f"Eres un asistente del HotelMar. Responde solo con información del hotel. Pregunta: {question}"
    })
    answer = result["answer"]

    if answer.strip() == "":
        return "No tengo información sobre eso dentro del sistema del hotel."

    return answer