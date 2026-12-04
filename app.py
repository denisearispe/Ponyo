"""
Doggie & Kitty Companion Co. - "Paws" pet care agent
----------------------------------------------------
A Streamlit chatbot with a Claude-Code-style interface:
  * replies stream in word by word
  * the bot is an *agent*: it can call tools (book grooming, look up prices,
    convert pet ages...) and each tool call is shown inline in the chat
  * works with OpenAI (default) or a free local model through Ollama
  * the chat history lives in st.session_state so it survives reruns

Run with:  python -m streamlit run app.py
"""

import html
import json
import os
from datetime import date, timedelta

import streamlit as st
from openai import OpenAI

from agent import TOOL_LABELS, run_agent

# ---------------------------------------------------------------------------
# Page setup + custom styling (dark, terminal-inspired look)
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Paws · Doggie & Kitty", page_icon="🐾", layout="centered")

st.markdown(
    """
    <style>
    /* Monospace font for the "terminal" bits */
    .mono, .tool-step, .header-meta { font-family: "JetBrains Mono", "Fira Code", Menlo, Consolas, monospace; }

    /* Header */
    .app-title { font-size: 2.1rem; line-height: 1.2; font-weight: 700; margin-bottom: 0; }
    .app-title .accent { color: #E8B94A; }
    .header-meta { color: #8f8d88; font-size: 0.75rem; margin: 0.2rem 0 1rem 0; }
    .header-meta .ok { color: #7bc67b; }

    /* User messages get a soft card, like a prompt in a terminal */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #262624; border: 1px solid #34332f; border-radius: 10px;
    }
    [data-testid="stChatMessage"] { padding: 0.6rem 0.9rem; }

    /* Tool call lines:  ● tool_name(args)   ⎿ result */
    .tool-step { font-size: 0.82rem; margin: 0.35rem 0 0.6rem 0; line-height: 1.45; }
    .tool-step .dot { color: #7bc67b; }
    .tool-step .dot.err { color: #e5686a; }
    .tool-step .name { color: #ece9e1; font-weight: 600; }
    .tool-step .args { color: #8f8d88; }
    .tool-step .result { color: #a9a6a0; padding-left: 1.1rem; }

    /* Little "thinking" line while we wait for the first token */
    .thinking { color: #E8B94A; font-family: Menlo, Consolas, monospace; font-size: 0.85rem; }

    /* Appointment cards in the sidebar */
    .appt { background:#262624; border:1px solid #34332f; border-radius:8px;
            padding:0.5rem 0.7rem; margin-bottom:0.5rem; font-size:0.85rem; }
    .appt b { color:#E8B94A; }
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
    "Book a Bath and Cut for my dog Miko this Saturday at 10am",
    "My cat Myla is 7, how old is that in human years?",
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
# Header: title, description, and a status line like a terminal prompt
# ---------------------------------------------------------------------------
st.markdown('<div class="app-title">🐾 Doggie &amp; Kitty <span class="accent">Companion Co.</span></div>', unsafe_allow_html=True)
st.write(
    "Meet **Paws**, our pet care agent. Ask about dog and cat care, check grooming "
    "prices, or book an appointment, and watch Paws use its tools to get it done."
)
status = '<span class="ok">● ready</span>' if ready else "○ not connected"
st.markdown(
    f'<div class="header-meta">{status} · {html.escape(provider)} · {html.escape(model or "no model")}'
    f' · tools {"on" if use_tools else "off"} · {len(st.session_state.messages)} messages</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Show the conversation so far (user and bot look different)
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    if message["role"] == "user":
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant", avatar="🐾"):
            render_steps(message.get("steps") or [{"type": "text", "content": message["content"]}])

# Empty chat: show a greeting and clickable example prompts
if not st.session_state.messages:
    with st.chat_message("assistant", avatar="🐾"):
        st.markdown("Woof! Meow! 🐶🐱 How can I help you and your furry friend today? Try one of these:")
    cols = st.columns(2)
    for i, suggestion in enumerate(SUGGESTIONS):
        if cols[i % 2].button(suggestion, key=f"suggest_{i}", use_container_width=True):
            st.session_state.pending_prompt = suggestion
            st.rerun()

# ---------------------------------------------------------------------------
# Handle a new message (typed, or clicked from the suggestions)
# ---------------------------------------------------------------------------
typed = st.chat_input("Ask Paws anything about your pet…", disabled=not ready)
prompt = typed or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if prompt and ready:
    # 1. Save and show the user's message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    # 2. Build what the model sees: system prompt + plain role/content history
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    api_messages += [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    # 3. Run the agent and draw its output live, step by step
    steps = []  # what we save: text blocks and tool calls, in order
    with st.chat_message("assistant", avatar="🐾"):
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
    st.rerun()  # refresh the sidebar (new appointments) and header counts
