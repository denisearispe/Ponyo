# 🐾 Doggie & Kitty Companion Co. – Pet Care Chatbot

A Streamlit chatbot named **Paws** that helps customers of Doggie & Kitty
Companion Co. with pet care questions, our grooming services (Bath,
Bath and Nail Clip, Bath and Cut), and our eco-friendly products. It uses
an OpenAI model and remembers the conversation with `st.session_state`.

## Features
- Chat interface built with `st.chat_input` and `st.chat_message`
  (user 🧑 and bot 🐾 messages shown with different avatars)
- Full chat history saved in `st.session_state.messages` as a list of
  `{"role": ..., "content": ...}` dictionaries
- System prompt that gives the bot its purpose and personality
- Model picker and a **Clear chat** button in the sidebar
- API key read from `st.secrets` or an environment variable – never in the code

## How to run

1. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Add your OpenAI API key. Either copy the example secrets file:
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```
   and paste your key into `.streamlit/secrets.toml`, **or** set an
   environment variable:
   ```bash
   export OPENAI_API_KEY="sk-..."          # macOS / Linux
   setx OPENAI_API_KEY "sk-..."            # Windows (open a new terminal after)
   ```
3. Start the app:
   ```bash
   python -m streamlit run app.py
   ```
4. Open http://localhost:8501 in your browser and start chatting.

## Files
| File | Purpose |
|------|---------|
| `app.py` | The Streamlit chatbot app |
| `requirements.txt` | Python packages needed |
| `.streamlit/config.toml` | Colors to match the Doggie & Kitty site |
| `.streamlit/secrets.toml.example` | Template for your API key |
| `.gitignore` | Keeps `secrets.toml` (your key) out of GitHub |
