import gradio as gr
from src.agents import AgentsFlow  # adjust module name if AgentsFlow lives elsewhere

flow = AgentsFlow()


def chat_fn(message: str, history: list[dict]) -> str:
    return flow.ask(message)


demo = gr.ChatInterface(
    fn=chat_fn,
    title="University Admissions Assistant",
    description="Ask about indexed universities (McGill, Toronto and Waterloo universities) or external programs.",
    examples=[
        "What are the admission requirements?",
        "Compare tuition and deadlines across universities.",
    ],
)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())  # in Gradio 6.x, theme belongs on launch()