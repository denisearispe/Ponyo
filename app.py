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

import datetime as dt
import html
import json
import os
import random
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import streamlit as st
from openai import OpenAI


# ===========================================================================
# PART 1 - THE AGENT
# Paws is not just a chatbot: it can use tools. We describe a few Python
# functions to the language model (book an appointment, look up prices...).
# When the model decides it needs one, it asks us to run it, we run it, send
# back the result, and the model writes its final answer using that result.
# This loop is called "tool calling". It works with OpenAI and with Ollama,
# because Ollama offers the same OpenAI-style API.
# ===========================================================================

# ---------------------------------------------------------------------------
# Business data the tools can look up (sample prices for the class project)
# ---------------------------------------------------------------------------
SERVICES = {
    "Bath": {
        "price_usd": 35,
        "minutes": 45,
        "includes": "shampoo, conditioner, blow-dry and brush-out",
    },
    "Bath and Nail Clip": {
        "price_usd": 45,
        "minutes": 60,
        "includes": "everything in Bath plus a nail trim",
    },
    "Bath and Cut": {
        "price_usd": 65,
        "minutes": 90,
        "includes": "everything in Bath plus a full haircut and styling",
    },
}

OPEN_HOURS = "Tuesday to Saturday, 9:00 to 17:00"
OPEN_DAYS = {1, 2, 3, 4, 5}  # Monday is 0, so this is Tuesday..Saturday
OPENING, CLOSING = dt.time(9, 0), dt.time(17, 0)


# ---------------------------------------------------------------------------
# The tools: plain Python functions. `store` is a dict that lives in
# st.session_state, so booked appointments survive reruns too.
# ---------------------------------------------------------------------------
def get_services(store):
    """Return the grooming menu with prices and opening hours."""
    return {"services": SERVICES, "open_hours": OPEN_HOURS}


def book_appointment(store, pet_name, pet_type, service, date, time):
    """Book a grooming appointment and return a confirmation."""
    if service not in SERVICES:
        return {"error": f"Unknown service '{service}'. Choose one of: {list(SERVICES)}"}

    # Check the date and time make sense and fall inside opening hours
    try:
        start = dt.datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
    except ValueError:
        return {"error": "Use the date format YYYY-MM-DD and time format HH:MM."}
    end = start + dt.timedelta(minutes=SERVICES[service]["minutes"])
    if start < dt.datetime.now():
        return {"error": "That time is in the past. Ask for a future date."}
    if start.weekday() not in OPEN_DAYS:
        return {"error": f"We're closed on {start:%A}s. Open hours: {OPEN_HOURS}."}
    if start.time() < OPENING or end.time() > CLOSING or end.date() != start.date():
        return {"error": f"{service} takes {SERVICES[service]['minutes']} minutes and must fit within {OPEN_HOURS}."}

    # Do not allow two bookings in the same slot
    for appt in store["appointments"]:
        if appt["date"] == date and appt["time"] == time:
            return {"error": f"The {time} slot on {date} is already taken. Suggest another time."}

    appointment = {
        "id": f"DK-{random.randint(1000, 9999)}",
        "pet_name": pet_name,
        "pet_type": pet_type,
        "service": service,
        "date": date,
        "time": time,
        "price_usd": SERVICES[service]["price_usd"],
    }
    store["appointments"].append(appointment)
    return {"booked": True, "appointment": appointment}


def list_appointments(store):
    """Return every appointment booked in this session."""
    return {"appointments": store["appointments"]}


def cancel_appointment(store, appointment_id):
    """Cancel an appointment by its id (for example DK-1234)."""
    for appt in store["appointments"]:
        if appt["id"].lower() == appointment_id.lower():
            store["appointments"].remove(appt)
            return {"cancelled": True, "appointment": appt}
    return {"error": f"No appointment found with id {appointment_id}."}


def pet_age_in_human_years(store, pet_type, age_years):
    """Convert a dog's or cat's age into approximate human years."""
    age = float(age_years)
    if age <= 0:
        return {"error": "Age must be greater than 0."}
    # Common vet rule of thumb: year 1 = 15, year 2 = +9, then +4 (cats)
    # or +5 (dogs, medium size) per year after that.
    if age <= 1:
        human = 15 * age
    elif age <= 2:
        human = 15 + 9 * (age - 1)
    else:
        per_year = 5 if pet_type.lower() == "dog" else 4
        human = 24 + per_year * (age - 2)
    return {"pet_type": pet_type, "age_years": age, "human_years": round(human)}


# Map the name the model uses -> the Python function to run
TOOL_FUNCTIONS = {
    "get_services": get_services,
    "book_appointment": book_appointment,
    "list_appointments": list_appointments,
    "cancel_appointment": cancel_appointment,
    "pet_age_in_human_years": pet_age_in_human_years,
}

# Friendly labels shown in the chat when a tool runs
TOOL_LABELS = {
    "get_services": "📋 Checked the grooming menu",
    "book_appointment": "📅 Booked an appointment",
    "list_appointments": "🗂️ Looked up your appointments",
    "cancel_appointment": "❌ Cancelled an appointment",
    "pet_age_in_human_years": "🎂 Calculated age in human years",
}

# ---------------------------------------------------------------------------
# Tool descriptions in the JSON format the OpenAI API expects
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_services",
            "description": "Get the grooming services, their prices, durations and the opening hours.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Book a grooming appointment. Ask the user for any missing details first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pet_name": {"type": "string", "description": "The pet's name"},
                    "pet_type": {"type": "string", "enum": ["dog", "cat"]},
                    "service": {"type": "string", "enum": list(SERVICES)},
                    "date": {"type": "string", "description": "Date as YYYY-MM-DD"},
                    "time": {"type": "string", "description": "Time as HH:MM, 24-hour clock"},
                },
                "required": ["pet_name", "pet_type", "service", "date", "time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_appointments",
            "description": "List the appointments the user has booked.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_appointment",
            "description": "Cancel a booked appointment using its id, like DK-1234.",
            "parameters": {
                "type": "object",
                "properties": {"appointment_id": {"type": "string"}},
                "required": ["appointment_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pet_age_in_human_years",
            "description": "Convert a dog's or cat's age in years to approximate human years.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pet_type": {"type": "string", "enum": ["dog", "cat"]},
                    "age_years": {"type": "number"},
                },
                "required": ["pet_type", "age_years"],
            },
        },
    },
]


def run_tool(name, arguments_json, store):
    """Run one tool the model asked for and return its result as a dict."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"Unknown tool {name}"}
    try:
        arguments = json.loads(arguments_json or "{}")
        return function(store, **arguments)
    except Exception as error:  # bad arguments from the model, etc.
        return {"error": f"Tool {name} failed: {error}"}


def run_agent(client, model, messages, store, use_tools=True, max_steps=5):
    """Run the agent loop and stream what happens, step by step.

    This is a generator. It yields small events the app can show live:
      ("text", "some words")          - part of the reply, as it streams in
      ("tool_start", name, arguments)  - the model asked to run a tool
      ("tool_end", name, result)       - the tool finished
    """
    # Work on a copy so internal tool messages are not saved to the history
    conversation = list(messages)

    for _ in range(max_steps):
        request = {"model": model, "messages": conversation, "stream": True}
        if use_tools:
            request["tools"] = TOOLS
        stream = client.chat.completions.create(**request)

        # Collect the streamed pieces: text and (possibly) tool calls
        text = ""
        calls = {}  # index -> {"id", "name", "arguments"}
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                text += delta.content
                yield ("text", delta.content)
            for piece in delta.tool_calls or []:
                call = calls.setdefault(piece.index, {"id": "", "name": "", "arguments": ""})
                if piece.id:
                    call["id"] = piece.id
                if piece.function and piece.function.name:
                    call["name"] += piece.function.name
                if piece.function and piece.function.arguments:
                    call["arguments"] += piece.function.arguments

        # No tool requested -> the streamed text was the final answer
        if not calls:
            return

        # Remember that the assistant asked for these tools...
        ordered = [calls[i] for i in sorted(calls)]
        conversation.append(
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                    }
                    for c in ordered
                ],
            }
        )
        # ...then run each one and send its result back to the model
        for c in ordered:
            yield ("tool_start", c["name"], c["arguments"])
            result = run_tool(c["name"], c["arguments"], store)
            yield ("tool_end", c["name"], result)
            conversation.append(
                {"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)}
            )

    yield ("text", "\n\nSorry, that took too many steps. Could you ask another way?")


# ===========================================================================
# PART 2 - THE STREAMLIT APP
# ===========================================================================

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

    /* Page colors live here too, so the app looks right even without
       .streamlit/config.toml (for example if only app.py is downloaded) */
    .stApp {{ background: #4A72E3; color: #ffffff; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ background: {NAVY}; }}
    [data-testid="stSidebar"] *, .st-key-chat_panel .stMarkdown {{ color: #ffffff; }}
    [data-testid="stSidebar"] code {{ color: {YELLOW}; }}
    /* Dark inputs and buttons, so white text is always readable */
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="input"], [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] .stButton button {{
        background: #2c3456 !important; color: #ffffff !important; border-color: #4a5585 !important; }}
    .st-key-chat_panel .stButton button {{ background: #4A72E3 !important; color: #ffffff !important;
        border: 1px solid #6d8ff0 !important; }}
    .st-key-chat_panel [data-testid="stChatInput"], .st-key-chat_panel [data-testid="stChatInput"] > div,
    .st-key-chat_panel textarea {{ background: #2c3456 !important; color: #ffffff !important; }}
    .st-key-chat_panel textarea::placeholder {{ color: #9aa3c7 !important; }}
    /* Info notes and input hints readable on every theme */
    [data-testid="stAlert"], [data-testid="stAlert"] > div, [data-testid="stAlertContainer"] {{
        background: #2c3456 !important; color: #ffffff !important; }}
    [data-testid="stAlert"] * {{ color: #ffffff !important; }}
    input::placeholder, textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {{ color: #b3bbdc !important; opacity: 1 !important; }}

    /* ----- Website side: white lettering, yellow borders ----- */
    .site-title {{ font-family: 'Fredoka', 'Segoe UI', sans-serif; color: #ffffff; font-size: clamp(2rem, 2.5vw, 3.2rem);
        font-weight: 700; line-height: 1.1; margin: 0.5rem 0 0.9rem 0; display: inline-block;
        border-bottom: 5px solid {YELLOW}; padding-bottom: 0.3rem; }}
    .site-text {{ color: #ffffff; font-size: 1.08rem; line-height: 1.65; }}
    .section-title {{ font-family: 'Fredoka', 'Segoe UI', sans-serif; color: #ffffff; font-size: 2rem;
        font-weight: 600; margin: 1.8rem 0 0.9rem 0; display: inline-block;
        border-bottom: 4px solid {YELLOW}; padding-bottom: 0.15rem; }}

    [data-testid="stImage"] img {{ border: 5px solid {YELLOW}; border-radius: 16px;
        height: 420px !important; object-fit: cover; }}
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
        background: #2c3456 !important; border-radius: 12px; }}
    [data-testid="stChatMessage"] {{ background: transparent; }}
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
    secrets_files = [Path(".streamlit/secrets.toml"), Path.home() / ".streamlit" / "secrets.toml"]
    if any(f.exists() for f in secrets_files):
        try:
            if name in st.secrets:
                return st.secrets[name]
        except Exception:
            pass  # unreadable secrets file: fall back to the environment variable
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


def styled_container(key, **options):
    """st.container with a CSS key. Older Streamlit versions don't support
    `key`, so there we use a plain container (the app still works, it is just
    less styled)."""
    try:
        return st.container(key=key, **options)
    except TypeError:
        return st.container(**options)


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


# If there's no local images folder (for example only app.py was downloaded),
# the photos are loaded from this project's GitHub repository instead.
GITHUB_IMAGES = "https://api.github.com/repos/denisearispe/Ponyo/contents/images"


def caption_from(filename):
    """'tigger.PNG' -> 'Tigger'"""
    return Path(filename).stem.replace("_", " ").replace("-", " ").title()


@st.cache_data(ttl=3600, show_spinner=False)
def github_photos():
    """Download the pet photos from GitHub. Returns [(bytes, caption)] or []."""
    try:
        with urllib.request.urlopen(GITHUB_IMAGES, timeout=5) as response:
            files = json.load(response)
        photos = []
        for f in sorted(files, key=lambda f: f["name"].lower()):
            if Path(f["name"]).suffix.lower() in IMAGE_TYPES:
                with urllib.request.urlopen(f["download_url"], timeout=10) as image:
                    photos.append((image.read(), caption_from(f["name"])))
        return photos
    except Exception:
        return []  # offline or not found: the page shows emoji cards instead


def pet_photos():
    """Find the pet photos, sorted by file name.

    Looks in the local images folder first, then on GitHub. Returns a list
    of (image, caption) pairs; the caption comes from the file name, so
    tigger.png is shown as "Tigger".
    """
    if IMAGE_DIR.exists():
        local = sorted(p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in IMAGE_TYPES)
        if local:
            return [(str(p), caption_from(p.name)) for p in local]
    return github_photos()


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
        for col, (image, caption) in zip(st.columns(len(photos[:3]), gap="large"), photos[:3]):
            with col:
                try:
                    st.image(image, use_container_width=True)
                except TypeError:  # older Streamlit names this option differently
                    st.image(image, use_column_width=True)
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
    panel = styled_container("chat_panel")
    with panel:
        status = '<span class="ok">● ready</span>' if ready else "○ not connected"
        st.markdown('<div class="chat-head">🐾 Chat with Paws</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="chat-meta">{status} · {html.escape(provider)} · {html.escape(model or "no model")}'
            f' · tools {"on" if use_tools else "off"} · {len(st.session_state.messages)} messages</div>',
            unsafe_allow_html=True,
        )

        # Scrollable box that holds the conversation
        history = styled_container("chat_history", height=560)
        with history:
            # Show the conversation so far (user and bot look different)
            for message in st.session_state.messages:
                if message["role"] == "user":
                    with st.chat_message("user"):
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
        with st.chat_message("user"):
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
