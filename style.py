custom_css = """
/* Force the whole chatbot window and inner scroll area to white */
#chatbot-window,
#chatbot-window .wrapper,
#chatbot-window .bubble-wrap,
#chatbot-window .message-wrap,
#chatbot-window > div {
    background-color: #ddd5d0 !important;
    background: #ddd5d0 !important;
}

/* User bubble + text */
#chatbot-window .message.user,
#chatbot-window .message.user * {
    background-color: #b8b8aa !important;
    color: #000000 !important;
}

/* Bot bubble + text (fixes the light-gray "Hello there..." text) */
#chatbot-window .message.bot,
#chatbot-window .message.bot * {
    background-color: #7f9183 !important;
    color: #ffffff !important;
}

#admissions-header,
#admissions-header * {
    color: #030303 !important;
    text-align: center !important;
}


#msg-box,
#msg-box > div {
    background-color: #7f9183 !important;
    color: #ffffff !important;
}

#msg-box textarea {
    background-color: #9FB4A3 !important;
    color: #ffffff !important;
}

#msg-box textarea::placeholder {
    color: #586f6b !important;
}

#msg-box label,
#msg-box [data-testid="block-info"],
#msg-box label span,
#msg-box [data-testid="block-info"] * {
    background-color: transparent !important; /* label strip background */
    color: #ffffff !important;            /* label text color */
}

/* Send button */
#send-btn {
    background-color: #FFBA3A !important;
    color: #000000 !important;
}
#send-btn:hover {
    background-color: #FFC559 !important;
    color: #000000 !important;
}

/* Clear button */
#clear-btn {
    background-color: #7f9183 !important;
    color: #000000 !important;
}
#clear-btn:hover {
    background-color: #96AA9A !important;
    color: #000000 !important;
}
"""