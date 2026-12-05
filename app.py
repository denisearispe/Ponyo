"""
Doggie & Kitty Companion Co. - website with the "Paws" chatbot
--------------------------------------------------------------
The page looks like our company website (blue, white lettering, yellow borders, the
pet photos and the grooming services), with Paws, our AI chatbot, in a
panel on the right side.

  * user and bot messages are shown with st.chat_message, typed with st.chat_input
  * the chat history is a list of {"role", "content"} dicts in st.session_state
  * replies come from an OpenAI model (or a local Ollama model) and stream in
  * Paws is an *agent*: it can call tools (book grooming, look up prices,
    convert pet ages...) and each tool call is shown inline in the chat
  * the API key is never in the code (st.secrets, environment variable,
    or the password box in the sidebar)

Run with:  python -m streamlit run app.py
"""

import html
import json
import os
from datetime import date, timedelta
from pathlib import Path

import streamlit as st
from openai import OpenAI

from agent import OPEN_HOURS, SERVICES, TOOL_LABELS, run_agent

# ---------------------------------------------------------------------------
# Page setup + styling: blue page, white lettering, yellow borders
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Doggie & Kitty Companion Co.", page_icon="🐾", layout="wide")

YELLOW = "#F2D14B"
NAVY = "#1E2230"

st.markdown(
    f"""
    <style>
    /* Fonts: Fredoka for headings, Nunito for text (Google Fonts) */
    @import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@400;600;700&display=swap');
    .stMarkdown, .stButton button, [data-testid="stChatInputTextArea"], .stAlert {{
        font-family: 'Nunito', 'Segoe UI', sans-serif; }}

    /* ----- Website side: white lettering, yellow borders ----- */
    .site-title {{ font-family: 'Fredoka', 'Segoe UI', sans-serif; color: #ffffff; font-size: clamp(2rem, 2.5vw, 3.2rem);
        font-weight: 700; line-height: 1.1; margin: 0.5rem 0 0.9rem 0; display: inline-block;
        border-bottom: 5px solid {YELLOW}; padding-bottom: 0.3rem; }}
    .site-text {{ color: #ffffff; font-size: 1.08rem; line-height: 1.65; }}
    .section-title {{ font-family: 'Fredoka', 'Segoe UI', sans-serif; color: #ffffff; font-size: 2rem;
        font-weight: 600; margin: 1.8rem 0 0.9rem 0; display: inline-block;
        border-bottom: 4px solid {YELLOW}; padding-bottom: 0.15rem; }}

    [data-testid="stImage"] img {{ border: 5px solid {YELLOW}; border-radius: 16px; }}
    .photo-placeholder {{ border: 5px solid {YELLOW}; background: rgba(30, 34, 48, 0.35); border-radius: 16px;
        height: 300px; display: flex; align-items: center; justify-content: center; font-size: 6rem; }}
    .photo-caption {{ text-align: center; color: #ffffff; font-size: 0.95rem; margin-top: 0.4rem; }}

    .service-card {{ background: rgba(30, 34, 48, 0.35); color: #ffffff; border: 3px solid {YELLOW};
        border-radius: 16px; padding: 1rem 1.2rem; height: 100%; }}
    .service-card h3 {{ font-family: 'Fredoka', 'Segoe UI', sans-serif; color: #ffffff; font-size: 1.35rem;
        font-weight: 600; margin: 0 0 0.3rem 0; padding: 0; }}
    .service-card .price {{ font-family: 'Fredoka', 'Segoe UI', sans-serif; color: {YELLOW};
        font-size: 1.7rem; font-weight: 700; }}
    .service-card .meta {{ font-size: 0.9rem; opacity: 0.85; }}
    .hours {{ color: #ffffff; font-weight: 600; margin-top: 0.9rem; }}

    /* ----- Chat panel on the right ----- */
    .st-key-chat_panel {{ background: {NAVY}; border: 2px solid {YELLOW}; border-radius: 18px;
        padding: 1rem 1rem 0.6rem 1rem; }}
    .chat-head {{ font-family: 'Fredoka', 'Segoe UI', sans-serif; color: #ffffff; font-size: 1.5rem; font-weight: 600; margin: 0; }}
    .chat-meta {{ color: #9aa3c7; font-size: 0.72rem; margin-bottom: 0.4rem;
        font-family: Menlo, Consolas, monospace; }}
    .chat-meta .ok {{ color: #7bc67b; }}
    .st-key-chat_history {{ border: none !important; }}

    /* User messages get their own card so they look different from Paws */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        background: #2c3456; border-radius: 12px; }}
    [data-testid="stChatMessage"] {{ padding: 0.55rem 0.8rem; }}

    /* Tool call lines:  ● tool_name(args)   ⎿ result */
    .tool-step {{ font-family: Menlo, Consolas, monospace; font-size: 0.78rem; margin: 0.3rem 0 0.6rem 0; line-height: 1.45; }}
    .tool-step .dot {{ color: #7bc67b; }}
    .tool-step .dot.err {{ color: #e5686a; }}
    .tool-step .name {{ color: #ffffff; font-weight: 600; }}
    .tool-step .args {{ color: #9aa3c7; }}
    .tool-step .result {{ color: #c3c9e4; padding-left: 1.1rem; }}
    .thinking {{ color: {YELLOW}; font-family: Menlo, Consolas, monospace; font-size: 0.85rem; }}

    /* Appointment cards in the sidebar */
    .appt {{ background: #2c3456; border-radius: 8px; padding: 0.5rem 0.7rem; margin-bottom: 0.5rem; font-size: 0.85rem; }}
    .appt b {{ color: {YELLOW}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# System prompt: gives Paws its purpose, personality and rules
# ---------------------------------------------------------------------------
# The next 14 days with weekday names, so the model never guesses a date
CALENDAR = "\n".join(
    f"- {date.today() + timedelta(days=i):%A %Y-%m-%d}" + (" (today)" if i == 0 else "")
    for i in range(14)
)

SYSTEM_PROMPT = f"""You are Paws, the friendly assistant agent for Doggie & Kitty
Companion Co., a pet care business that believes every pet deserves love and
care. All of our products are ethically sourced and environmentally friendly.
Today is {date.today():%A %Y-%m-%d}.
Use this calendar to turn words like "Monday" or "next Friday" into dates
(never work out dates yourself):
{CALENDAR}

You can use tools:
- get_services: grooming menu, prices and opening hours. Use it before
  quoting any price, never guess prices.
- book_appointment / list_appointments / cancel_appointment: manage grooming
  bookings. Before booking, make sure you know the pet's name, dog or cat,
  the service, the date and the time. Ask for anything missing. Convert
  words like "tomorrow" or "Friday" into a real YYYY-MM-DD date.
- pet_age_in_human_years: convert a pet's age.

Style:
- Warm, upbeat and concise: a few sentences or a short bullet list.
- Use Markdown (bold, bullets) when it makes answers easier to read.
- Health worries or emergencies: recommend contacting a veterinarian.
  You never give medical diagnoses.
- If asked about something unrelated to pets or our business, politely
  steer the conversation back to pets.
"""

# Example prompts shown as buttons when the chat is empty
SUGGESTIONS = [
    "What grooming services do you offer?",
    "Book a Bath and Cut for my dog this Saturday at 10am",
    "My cat is 7, how old is that in human years?",
    "Tips for keeping a pug cool in summer?",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_setting(name, default=None):
    """Read a setting from .streamlit/secrets.toml, then environment variables.

    This keeps the API key out of the code.
    """
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass  # no secrets.toml file, that's fine
    return os.environ.get(name, default)


@st.cache_data(ttl=30, show_spinner=False)
def list_ollama_models(base_url):
    """Ask the local Ollama server which models are downloaded."""
    try:
        client = OpenAI(base_url=base_url, api_key="ollama", timeout=3)
        return sorted(m.id for m in client.models.list())
    except Exception:
        return None  # Ollama is not running


def short_args(arguments_json):
    """Turn '{"pet_name": "Miko"}' into 'pet_name="Miko"' for display."""
    try:
        args = json.loads(arguments_json or "{}")
    except json.JSONDecodeError:
        return arguments_json
    return ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items())


def summarize_result(name, result):
    """One short, human-readable line describing a tool result."""
    if "error" in result:
        return result["error"]
    if name == "book_appointment":
        a = result["appointment"]
        return f"Booked {a['id']} · {a['service']} for {a['pet_name']} · {a['date']} {a['time']} · ${a['price_usd']}"
    if name == "get_services":
        return " · ".join(f"{s} ${d['price_usd']}" for s, d in result["services"].items())
    if name == "list_appointments":
        return f"{len(result['appointments'])} appointment(s) found"
    if name == "cancel_appointment":
        return f"Cancelled {result['appointment']['id']}"
    if name == "pet_age_in_human_years":
        return f"{result['age_years']:g} {result['pet_type']} years ≈ {result['human_years']} human years"
    return "done"


def tool_html(name, arguments, result=None):
    """HTML for one Claude-Code-style tool line (result=None means running)."""
    failed = result is not None and "error" in result
    dot = '<span class="dot err">●</span>' if failed else '<span class="dot">●</span>'
    label = html.escape(TOOL_LABELS.get(name, name))
    head = (
        f'{dot} <span class="name">{html.escape(name)}</span>'
        f'<span class="args">({html.escape(short_args(arguments))})</span>'
    )
    if result is None:
        body = f'<div class="result">⎿ running… {label}</div>'
    else:
        body = f'<div class="result">⎿ {html.escape(summarize_result(name, result))}</div>'
    return f'<div class="tool-step">{head}{body}</div>'


def render_steps(steps):
    """Draw a saved assistant reply: text blocks and tool lines in order."""
    for step in steps:
        if step["type"] == "text":
            st.markdown(step["content"])
        else:
            st.markdown(tool_html(step["name"], step["arguments"], step["result"]), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state: chat history + booked appointments survive every rerun.
# Each message is a dict like {"role": "user", "content": "..."}; assistant
# messages also keep "steps" so tool calls can be redrawn after a rerun.
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "store" not in st.session_state:
    st.session_state.store = {"appointments": []}
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# ---------------------------------------------------------------------------
# Sidebar: model provider, tools switch, appointments and Clear chat
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    provider = st.radio("Model provider", ["OpenAI", "Ollama (local)"], horizontal=True)

    if provider == "OpenAI":
        # The key is never written in the code. It comes from
        # .streamlit/secrets.toml or the OPENAI_API_KEY environment variable,
        # or the user can paste it into this password box (kept only in
        # memory for this browser session).
        api_key = get_setting("OPENAI_API_KEY")
        if not api_key:
            api_key = st.text_input(
                "OpenAI API key",
                type="password",
                placeholder="Paste your sk-... key here",
                help="Or put OPENAI_API_KEY in .streamlit/secrets.toml (see README).",
            ).strip()
        model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o", "gpt-4.1"])
        client = OpenAI(api_key=api_key) if api_key else None
        ready = client is not None
        if not ready:
            st.info("👆 Paste your OpenAI API key above to start chatting.")
    else:
        base_url = get_setting("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        models = list_ollama_models(base_url)
        if models:
            default = models.index("llama3.1:latest") if "llama3.1:latest" in models else 0
            model = st.selectbox("Model", models, index=default)
            client = OpenAI(base_url=base_url, api_key="ollama")  # Ollama ignores the key
            ready = True
        else:
            model, client, ready = None, None, False
            st.warning(
                "Ollama isn't running or has no models.\n\n"
                "1. Install it from ollama.com\n"
                "2. Run `ollama pull llama3.1`\n"
                "3. Refresh this page"
            )

    use_tools = st.toggle("Agent tools", value=True, help="Let Paws book appointments, look up prices, and more.")

    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Live view of what the agent has booked
    st.markdown("### 📅 Appointments")
    appointments = st.session_state.store["appointments"]
    if not appointments:
        st.caption("None yet. Ask Paws to book one!")
    for a in appointments:
        st.markdown(
            f'<div class="appt"><b>{html.escape(a["id"])}</b> · {html.escape(a["pet_name"])} '
            f'({html.escape(a["pet_type"])})<br>{html.escape(a["service"])} · ${a["price_usd"]}<br>'
            f'{html.escape(a["date"])} at {html.escape(a["time"])}</div>',
            unsafe_allow_html=True,
        )

    st.caption("Paws gives general pet care info, not veterinary advice.")


# ---------------------------------------------------------------------------
# Page layout: website on the left, Paws chat panel on the right
# ---------------------------------------------------------------------------
site, chat = st.columns([3, 2], gap="large")

IMAGE_DIR = Path(__file__).parent / "images"


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def pet_photos():
    """Find every photo in the images folder, sorted by file name.

    Returns a list of (path, caption) pairs. The caption comes from the
    file name, so images/tigger.png is shown as "Tigger".
    """
    if not IMAGE_DIR.exists():
        return []
    photos = sorted(p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    return [(str(p), p.stem.replace("_", " ").replace("-", " ").title()) for p in photos]


# ----- Left: the company website -----
with site:
    st.markdown('<div class="site-title">Doggie &amp; Kitty Companion Co.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="site-text">Our business focuses on ensuring every pet gets the care and attention '
        "they deserve. Every being deserves to be loved and cared for, and we are committed to providing "
        "the best products and services for our furry friends. All our products are ethically sourced and "
        "environmentally friendly, ensuring that we not only care for pets but also for the planet. "
        "<br><br>Have a question? <b>Chat with Paws</b>, our AI assistant, on the right. Paws can answer pet "
        "care questions and book your grooming appointment.</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    # Pet photos side by side (any photos in the images folder), or emoji
    # cards if the folder is empty
    photos = pet_photos()
    if photos:
        for col, (path, caption) in zip(st.columns(len(photos[:3]), gap="large"), photos[:3]):
            with col:
                st.image(path, use_container_width=True)
                st.markdown(f'<div class="photo-caption">{html.escape(caption)}</div>', unsafe_allow_html=True)
    else:
        for col, emoji in zip(st.columns(2, gap="large"), ["🐶", "🐱"]):
            col.markdown(f'<div class="photo-placeholder">{emoji}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Grooming Services</div>', unsafe_allow_html=True)
    # One yellow card per service, built from the same data Paws uses
    for col, (service, info) in zip(st.columns(len(SERVICES)), SERVICES.items()):
        col.markdown(
            f'<div class="service-card"><h3>{html.escape(service)}</h3>'
            f'<div class="price">${info["price_usd"]}</div>'
            f'<div class="meta">{info["minutes"]} minutes</div>'
            f'<p>{html.escape(info["includes"].capitalize())}.</p></div>',
            unsafe_allow_html=True,
        )
    st.markdown(f'<div class="hours">🕘 Open {OPEN_HOURS} · Ask Paws to book a visit!</div>', unsafe_allow_html=True)

# ----- Right: the Paws chat panel -----
with chat:
    panel = st.container(key="chat_panel")
    with panel:
        status = '<span class="ok">● ready</span>' if ready else "○ not connected"
        st.markdown('<div class="chat-head">🐾 Chat with Paws</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="chat-meta">{status} · {html.escape(provider)} · {html.escape(model or "no model")}'
            f' · tools {"on" if use_tools else "off"} · {len(st.session_state.messages)} messages</div>',
            unsafe_allow_html=True,
        )

        # Scrollable box that holds the conversation
        history = st.container(height=560, key="chat_history")
        with history:
            # Show the conversation so far (user and bot look different)
            for message in st.session_state.messages:
                if message["role"] == "user":
                    with st.chat_message("user", avatar=":material/person:"):
                        st.markdown(message["content"])
                else:
                    with st.chat_message("assistant", avatar="🐾"):
                        render_steps(message.get("steps") or [{"type": "text", "content": message["content"]}])

            # Empty chat: greeting plus clickable example questions
            if not st.session_state.messages:
                with st.chat_message("assistant", avatar="🐾"):
                    st.markdown("Woof! Meow! 🐶🐱 I'm **Paws**. How can I help you and your furry friend today?")
                for i, suggestion in enumerate(SUGGESTIONS):
                    if st.button(suggestion, key=f"suggest_{i}", use_container_width=True):
                        st.session_state.pending_prompt = suggestion
                        st.rerun()
                if not ready:
                    st.info("Paste your OpenAI API key in the sidebar (open it with **>>** at the top left) to start.")

        typed = st.chat_input("Ask Paws anything about your pet…", disabled=not ready)

# ---------------------------------------------------------------------------
# Handle a new message (typed, or clicked from the suggestions)
# ---------------------------------------------------------------------------
prompt = typed or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if prompt and ready:
    # 1. Save and show the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with history:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)

    # 2. Build what the model sees: system prompt + plain role/content history
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    api_messages += [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    # 3. Run the agent and draw its output live, step by step
    steps = []  # what we save: text blocks and tool calls, in order
    with history, st.chat_message("assistant", avatar="🐾"):
        thinking = st.empty()
        thinking.markdown('<span class="thinking">✻ Paws is thinking…</span>', unsafe_allow_html=True)
        # Placeholders for the text block / tool line currently being drawn
        ui = {"text": None, "tool": None}

        def run(with_tools):
            """Consume the agent's event stream and update the UI."""
            for event in run_agent(client, model, api_messages, st.session_state.store, use_tools=with_tools):
                thinking.empty()
                if event[0] == "text":
                    if not steps or steps[-1]["type"] != "text":
                        steps.append({"type": "text", "content": ""})
                        ui["text"] = st.empty()
                    steps[-1]["content"] += event[1]
                    ui["text"].markdown(steps[-1]["content"] + " ▌")
                elif event[0] == "tool_start":
                    _, name, arguments = event
                    ui["tool"] = st.empty()
                    ui["tool"].markdown(tool_html(name, arguments), unsafe_allow_html=True)
                    steps.append({"type": "tool", "name": name, "arguments": arguments, "result": None})
                elif event[0] == "tool_end":
                    steps[-1]["result"] = event[2]
                    ui["tool"].markdown(tool_html(steps[-1]["name"], steps[-1]["arguments"], event[2]), unsafe_allow_html=True)
            if ui["text"] is not None and steps and steps[-1]["type"] == "text":
                ui["text"].markdown(steps[-1]["content"])  # remove the cursor

        try:
            try:
                run(use_tools)
            except Exception as error:
                # Some local Ollama models can't use tools: retry without them
                if use_tools and not steps and "tool" in str(error).lower():
                    st.caption("This model doesn't support tools, so Paws is answering without them.")
                    run(False)
                else:
                    raise
        except Exception as error:
            thinking.empty()
            message = f"⚠️ Sorry, I couldn't reach the model. ({error})"
            st.markdown(message)
            steps.append({"type": "text", "content": message})

    # 4. Save the reply. "content" is the plain text sent to the model next
    #    time; "steps" lets us redraw tool calls after a rerun.
    reply_text = "\n\n".join(s["content"] for s in steps if s["type"] == "text").strip()
    st.session_state.messages.append({"role": "assistant", "content": reply_text or "(done)", "steps": steps})
    st.rerun()  # refresh the sidebar (new appointments) and the message count
