# 🐾 Paws – Doggie & Kitty Companion Co. Pet Care Agent

A Streamlit chatbot with a terminal-inspired, Claude-Code-style interface.
**Paws** answers dog and cat care questions and, because it is an **AI agent**,
it can also *do things*: look up grooming prices, book and cancel grooming
appointments, and convert pet ages to human years. Every tool call is shown
right in the chat, and replies stream in word by word.

It runs on an **OpenAI** model by default, or on a free local model through
**Ollama**.

## Features
- **Chat interface**: `st.chat_input` + `st.chat_message`. User messages
  appear in a card with a person icon; Paws' replies use a 🐾 avatar.
- **Memory**: the chat history is kept in `st.session_state.messages` as a
  list of `{"role": ..., "content": ...}` dictionaries, so it survives reruns.
  Booked appointments are stored in `st.session_state` too.
- **Agent tools** (`agent.py`): the model can call these Python functions:
  | Tool | What it does |
  |------|--------------|
  | `get_services` | Grooming menu, prices and opening hours |
  | `book_appointment` | Books a grooming slot and returns a confirmation id |
  | `list_appointments` | Shows what you've booked |
  | `cancel_appointment` | Cancels a booking by id |
  | `pet_age_in_human_years` | Converts a dog's or cat's age |
- **Streaming replies** with a live "thinking" indicator.
- **Sidebar**: choose OpenAI or Ollama, pick a model, turn agent tools
  on/off, see your appointments, and **Clear chat**.
- **Suggestion buttons** to start a conversation in one click.
- **No secrets in code**: the API key comes from `st.secrets` or an
  environment variable.

## How to run

1. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Add your OpenAI API key. Copy the example secrets file:
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```
   (on Windows: `copy .streamlit\secrets.toml.example .streamlit\secrets.toml`)
   and paste your key into `.streamlit/secrets.toml`. Or set the
   `OPENAI_API_KEY` environment variable instead.
3. Start the app:
   ```bash
   python -m streamlit run app.py
   ```
4. Open http://localhost:8501 and start chatting.

### Optional: run with a free local model (Ollama)
1. Install Ollama from https://ollama.com and open it.
2. Download a model that supports tools:
   ```bash
   ollama pull llama3.1
   ```
   (`qwen2.5` and `mistral-nemo` also work well with tools.)
3. Start the app. Ollama needs **no API key**: if you haven't added an
   OpenAI key, the app opens on **Ollama (local)** automatically. Otherwise
   pick it in the sidebar.

If a model doesn't support tools, Paws automatically answers without them.
If Ollama runs somewhere other than `http://localhost:11434`, set
`OLLAMA_BASE_URL` in `secrets.toml`.

## How the agent works
1. The user's message is added to `st.session_state.messages`.
2. `app.py` sends the system prompt plus the whole history to the model,
   together with a description of each tool (`TOOLS` in `agent.py`).
3. If the model wants to use a tool, `run_agent` runs the matching Python
   function, sends the result back, and asks the model again.
4. When the model answers with plain text, it is streamed to the screen and
   saved to the history.

## Files
| File | Purpose |
|------|---------|
| `app.py` | Streamlit interface, chat history and streaming display |
| `agent.py` | Tool functions, tool descriptions and the agent loop |
| `requirements.txt` | Python packages needed |
| `.streamlit/config.toml` | Dark theme |
| `.streamlit/secrets.toml.example` | Template for your API key |
| `.gitignore` | Keeps `secrets.toml` (your key) out of GitHub |

*Prices and appointments are sample data for this class project.
Paws gives general pet care information, not veterinary advice.*
