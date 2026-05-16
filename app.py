import gradio as gr
from rag_chain import ask

def chat(message, history):
    try:
        response = ask(message)
        return response  # Gradio gestiona el historial automáticamente
    except Exception as e:
        return f"Error: {str(e)}"

demo = gr.ChatInterface(
    fn=chat,
    title="🏨 HotelMar Assistant",
    description="Asistente inteligente del hotel con IA local (Ollama + RAG)"
)

if __name__ == "__main__":
    demo.launch()
