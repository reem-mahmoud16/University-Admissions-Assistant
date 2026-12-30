import gradio as gr
from style import custom_css
from src.agents import AgentsFlow
import re
import time

# Initialize your multi-agent flow once at startup
flow = AgentsFlow()


def respond(user_message, history):
    history = list(history or [])
    if not user_message or not user_message.strip():
        yield "", history
        return

    base_history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": "Reviewing answer..."},
    ]
    yield "", base_history

    answer = flow.ask(user_message) or ""

    tokens = re.findall(r"\S+\s*", answer)
    chunk_size = 3  # 2–4 words per tick

    partial = ""
    for i in range(0, len(tokens), chunk_size):
        partial += "".join(tokens[i : i + chunk_size])
        yield "", history + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": partial},
        ]
        time.sleep(0.025)


def clear_chat():
    # Clear the UI chat history (and optionally reset your agent memory)
    if hasattr(flow, "supervisor_agent") and hasattr(flow.supervisor_agent, "memory"):
        flow.supervisor_agent.memory.clear()
    return "", []


with gr.Blocks(title="University Admissions Assistant") as demo:
    gr.Markdown(
        """
        # University Admissions Assistant
        Ask about admission requirements, deadlines, tuition, and programs for **McGill University**, **University of Toronto**, and **University of Waterloo**.
        """,
        elem_id="admissions-header"
    )

    chatbot = gr.Chatbot(height=300, show_label=False, elem_id="chatbot-window")

    msg = gr.Textbox(
        label="Your question",
        placeholder="Type your question here (e.g., What are McGill's CS admission requirements?)...",
        show_label=True,
        container=True,
        elem_id="msg-box",
    )

    with gr.Row():
        send_btn = gr.Button("Send", variant="primary", elem_id="send-btn")
        clear_btn = gr.Button("Clear", variant="secondary", elem_id="clear-btn")

    # Send on button click or pressing Enter
    send_btn.click(fn=respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
    msg.submit(fn=respond, inputs=[msg, chatbot], outputs=[msg, chatbot])

    # Clear both textbox and chatbot (plus ConversationBufferWindowMemory)
    clear_btn.click(fn=clear_chat, inputs=None, outputs=[msg, chatbot])

theme = gr.themes.Soft(
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
).set(
    body_background_fill="#b8b8aa",          # outer page background
    body_background_fill_dark="#b8b8aa",     # dark-mode outer background
)


if __name__ == "__main__":
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        theme=theme,
        css=custom_css,
    )