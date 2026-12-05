# 🐾 Paws – Doggie & Kitty Companion Co. Pet Care Agent

A Streamlit app that looks like the Doggie & Kitty Companion Co. website (blue
page, white lettering, yellow borders, pet photos and grooming services) with
an AI chatbot panel on the right side.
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
- **Agent tools** (Part 1 of `app.py`): the model can call these Python functions:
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

## Pet photos
Put your pet photos in the `images` folder. Each file name becomes the
caption (`tigger.png` shows as "Tigger"). If there is no local `images`
folder (for example only `app.py` was downloaded), the app loads the photos
from this GitHub repository's `images` folder. Without photos anywhere it
shows 🐶 / 🐱 cards instead.

## Quick start (for grading)
Everything is in **one file, `app.py`**. It runs on its own, and the other
files only add the theme colors and pet photos.
```bash
pip install streamlit openai
python -m streamlit run app.py
```
Then paste the class OpenAI API key into the **OpenAI API key** box in the
sidebar (or set the `OPENAI_API_KEY` environment variable before running).
The key is never written in the code.

## How to run

1. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the app:
   ```bash
   python -m streamlit run app.py
   ```
3. Open http://localhost:8501 and paste your OpenAI API key into the
   **OpenAI API key** box in the sidebar. The key is only kept in memory
   and is never written in the code.

   To skip this step every time, save the key in `.streamlit/secrets.toml`
   (copy `.streamlit/secrets.toml.example`) or set the `OPENAI_API_KEY`
   environment variable.
4. Start chatting.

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
   together with a description of each tool (`TOOLS` in `app.py`).
3. If the model wants to use a tool, `run_agent` runs the matching Python
   function, sends the result back, and asks the model again.
4. When the model answers with plain text, it is streamed to the screen and
   saved to the history.

## Files
| File | Purpose |
|------|---------|
| `app.py` | The whole app: Part 1 is the agent (tools + tool-calling loop), Part 2 is the Streamlit interface |
| `requirements.txt` | Python packages needed |
| `.streamlit/config.toml` | Blue and yellow theme |
| `images/` | Pet photos shown on the site |
| `.streamlit/secrets.toml.example` | Template for your API key |
| `.gitignore` | Keeps `secrets.toml` (your key) out of GitHub |

*Prices and appointments are sample data for this class project.
Paws gives general pet care information, not veterinary advice.*
