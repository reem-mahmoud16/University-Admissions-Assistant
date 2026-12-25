import gradio as gr
from style import custom_css
from src.agents import AgentsFlow

# Initialize your multi-agent flow once at startup
flow = AgentsFlow()

def test_respond(user_message, history):
    if not user_message or not user_message.strip():
        return "", history

    # Call your existing Supervisor -> Writer -> Reviewer pipeline
    answer = "Hello there..."

    # Append messages in Gradio's OpenAI-style messages format
    history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": answer},
    ]
    return "", history

def respond(user_message, history):
    if not user_message or not user_message.strip():
        return "", history

    # Call your existing Supervisor -> Writer -> Reviewer pipeline
    answer = flow.ask(user_message)

    # Append messages in Gradio's OpenAI-style messages format
    history = history + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": answer},
    ]
    return "", history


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
    send_btn.click(fn=test_respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
    msg.submit(fn=test_respond, inputs=[msg, chatbot], outputs=[msg, chatbot])

    # Clear both textbox and chatbot (plus ConversationBufferWindowMemory)
    clear_btn.click(fn=clear_chat, inputs=None, outputs=[msg, chatbot])

theme = gr.themes.Soft(
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
).set(
    body_background_fill="#b8b8aa",          # outer page background
    body_background_fill_dark="#b8b8aa",     # dark-mode outer background
)


if __name__ == "__main__":
    demo.launch(theme=theme, css=custom_css)