"""
agent.py - the "agent" part of Paws.

Paws is not just a chatbot: it can use tools. We describe a few Python
functions to the language model (book an appointment, look up prices, ...).
When the model decides it needs one, it asks us to run it, we run it, send
back the result, and the model writes its final answer using that result.
This loop is called "tool calling" or "function calling".

It works with OpenAI and with Ollama, because Ollama offers the same
OpenAI-style API on http://localhost:11434/v1.
"""

import datetime as dt
import json
import random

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
