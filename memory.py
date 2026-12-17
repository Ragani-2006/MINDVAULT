
import json
from pathlib import Path

MEMORY_FILE = Path(__file__).resolve().parent / "chat_history.json"

MAX_EXCHANGES = 10
MAX_TOTAL_CHARACTERS = 30000
MAX_MESSAGE_CHARACTERS = 6000


def load_memory():

    if not MEMORY_FILE.exists():
        return []

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as file:
            history = json.load(file)

        if isinstance(history, list):
            return history[-MAX_EXCHANGES:]

        return []

    except (json.JSONDecodeError, OSError):
        return []


def save_memory(history):

    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(MEMORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)


def add_exchange(user_message, assistant_message):

    user_message = str(user_message)[:MAX_MESSAGE_CHARACTERS]
    assistant_message = str(assistant_message)[:MAX_MESSAGE_CHARACTERS]

    history = load_memory()

    history.append({
        "user": user_message,
        "assistant": assistant_message
    })

    history = history[-MAX_EXCHANGES:]

    # Remove oldest exchanges if the file becomes too large.
    while history:

        total_characters = sum(
            len(exchange["user"]) + len(exchange["assistant"])
            for exchange in history
        )

        if total_characters <= MAX_TOTAL_CHARACTERS:
            break

        history.pop(0)

    save_memory(history)

    return history


def get_memory():
    return load_memory()


def clear_memory():
    save_memory([])
