# University Admissions Assistant (`admissions-assistant:v1`)

## 01 — What does this application do?
University Admissions Assistant is a multi-agent Gradio application for answering admissions questions using indexed documents (RAG) and live web search.

* **Supervisor Agent (`SupervisorAgent`)**: Routes queries between `Ask_RAG_Agent` and `Ask_Researcher_Agent` (`TavilySearch`) with short-term memory (`k=8`) and a unified `query` tool parameter.
* **Writer Agent (`WriterAgent`)**: Synthesizes tool outputs into a structured draft (`WriterOutput`).
* **Reviewer Agent (`ReviewerAgent`)**: Checks grounding and completeness (`ReviewerOutput`), triggering up to 3 revision loops in `AgentsFlow.ask()`.
* **Web UI (`app.py`)**: Serves a queued Gradio interface bound to `0.0.0.0:7861`.

## 02 — What must be installed before it can run?
* **Python environment**: Python 3.12 with project dependencies (`.venv` or `/venv/main` on remote pods).
* **Ollama**: Running locally or on a reachable host with your target model pulled (verify with `ollama list` and `ollama ps`).
* **Docker (optional)**: Docker Engine/Desktop for building `admissions-assistant:v1` (keep `.venv`, `.git`, `__pycache__`, and large caches in `.dockerignore`).
* **Network/SSH access**: An SSH client if connecting to a remote GPU host.

## 03 — How do I open it on my own computer?
1. Start the app on the host:
   ```bash
   python app.py
   ```
   Or via Docker:
   ```bash
   docker run --rm -p 7861:7861 --env-file .env admissions-assistant:v1
   ```
2. If running on a remote GPU pod, open an SSH tunnel from your local machine:
   ```bash
   ssh -p 42017 root@70.78.140.110 -L 7861:localhost:7861
   ```
3. Open `http://localhost:7861` (or `http://127.0.0.1:7861`) in your browser—do not use `0.0.0.0:7861`, which triggers `ERR_ADDRESS_INVALID`.

## 04 — Which settings does it need?
Create a `.env` file in the project root before launching:

* `OLLAMA_BASE_URL`: Endpoint for your Ollama server (e.g., `http://localhost:11434`).
* `TAVILY_API_KEY`: API key for `TavilySearch` web lookups.
* **Launch & index flags**: Confirm `server_name="0.0.0.0"` and `server_port=7861` in `app.py`, and set `rebuild_RAG` only when you intentionally want to rebuild the vector index.

## 05 — How do I test it and put it online?
1. **Verify the port is free before starting**: `ss -tulpn | grep 7861`.
2. **Smoke-test both paths**: Submit one document-grounded admissions question (e.g., McGill requirements) and one external search question in the UI, confirming no `ValidationError` appears in logs.
3. **Build the image**:
   ```bash
   docker build -t admissions-assistant:v1 .
   ```
4. **Publish / deploy**: Push `admissions-assistant:v1` to your container registry, run it behind TLS/auth (or an SSH tunnel for private GPU access), and keep long-running host processes inside `tmux` or `screen`.

## 06 — What are its limits and safety rules?
* **Retry & latency limits**: `AgentsFlow.ask()` caps revisions at 3 attempts; cold VRAM loads can show `queue: 1/1` for tens of seconds.
* **Grounding & freshness**: Treat RAG citations and web results as drafts to verify against official university portals before publishing deadlines or fee rules.
* **Secrets & exposure**: Never commit `.env` or API keys to Git, and avoid exposing `0.0.0.0:7861` to the public internet without authentication and HTTPS.
* **Tool schema discipline**: Keep `Ask_RAG_Agent` and `Ask_Researcher_Agent` aligned on `query` so tool calls do not fail validation.