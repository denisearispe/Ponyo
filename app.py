"""
Doggie & Kitty Companion Co. - Pet Care Chatbot
------------------------------------------------
A Streamlit chat app that answers questions about pet care, our grooming
services, and our products. It sends the conversation to an OpenAI model
and keeps the chat history in st.session_state so it survives reruns.

Run with:  python -m streamlit run app.py
"""

import os

import streamlit as st
from openai import OpenAI

# ---------------------------------------------------------------------------
# Page setup: title, icon, and a short description of what the bot is for
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Doggie & Kitty Chatbot", page_icon="🐾")

st.title("🐾 Doggie & Kitty Companion Co.")
st.write(
    "Hi! I'm **Paws**, the virtual assistant for Doggie & Kitty Companion Co. "
    "Ask me about our grooming services, pet care tips for dogs and cats, "
    "or our ethically sourced, eco-friendly products."
)

# ---------------------------------------------------------------------------
# System prompt: tells the model who it is and how it should behave
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are Paws, a friendly and knowledgeable assistant for
Doggie & Kitty Companion Co., a pet care business that believes every pet
deserves love and care. All of our products are ethically sourced and
environmentally friendly.

Our grooming services:
- Bath: shampoo, conditioner, blow-dry and brush-out.
- Bath and Nail Clip: everything in Bath plus a nail trim.
- Bath and Cut: everything in Bath plus a full haircut and styling.

How to help customers:
- Answer questions about dog and cat care (feeding, grooming, exercise,
  behavior, enrichment) and about our services and products.
- Keep answers warm, clear, and short (a few sentences or a short list).
- If a question sounds like a medical emergency or a health problem,
  suggest contacting a veterinarian. You do not give medical diagnoses.
- If someone asks about something unrelated to pets or our business,
  politely steer the conversation back to pets.
"""

# Starting message shown before the user types anything
WELCOME_MESSAGE = {
    "role": "assistant",
    "content": "Woof! Meow! 🐶🐱 How can I help you and your furry friend today?",
}


def get_api_key():
    """Look up the OpenAI API key without hard-coding it.

    Checks .streamlit/secrets.toml first, then the OPENAI_API_KEY
    environment variable. Returns None if neither is set.
    """
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        # No secrets.toml file exists; fall back to the environment variable
        pass
    return os.environ.get("OPENAI_API_KEY")


# ---------------------------------------------------------------------------
# Sidebar: model choice and the Clear chat button
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox("OpenAI model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"])

    # Clear chat resets the history back to just the welcome message
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = [WELCOME_MESSAGE]
        st.rerun()

    st.caption("Paws gives general pet care info, not veterinary advice.")

# ---------------------------------------------------------------------------
# Chat history: a list of {"role": ..., "content": ...} dictionaries stored
# in st.session_state so it is kept every time Streamlit reruns the script
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [WELCOME_MESSAGE]

# Stop early with a helpful message if there is no API key
api_key = get_api_key()
if not api_key:
    st.error(
        "No OpenAI API key found. Add OPENAI_API_KEY to .streamlit/secrets.toml "
        "or set it as an environment variable (see README.md)."
    )
    st.stop()

client = OpenAI(api_key=api_key)

# Show every message so far; user and bot get different avatars/bubbles
for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "🐾"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# ---------------------------------------------------------------------------
# Handle a new message from the user
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask Paws about pet care or our services..."):
    # 1. Save and show the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    # 2. Send the system prompt + full conversation to the model
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    api_messages += st.session_state.messages

    with st.chat_message("assistant", avatar="🐾"):
        try:
            with st.spinner("Paws is thinking..."):
                response = client.chat.completions.create(
                    model=model,
                    messages=api_messages,
                    temperature=0.7,
                )
            reply = response.choices[0].message.content
        except Exception as error:
            reply = f"Sorry, I couldn't reach the model right now. ({error})"
        st.markdown(reply)

    # 3. Save the bot's reply so it stays in the history
    st.session_state.messages.append({"role": "assistant", "content": reply})
