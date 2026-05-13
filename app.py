import gradio as gr
from rag_chain import ask

#Funció chats
def chat(message, history):
    return ask(message)

#UI
gr.ChatInterface(
    fn=chat,
    title="HotelMar Assistant (RAG)",
    description="Assistent intel·ligent del hotel amb IA local (Ollama + RAG)"
).launch()