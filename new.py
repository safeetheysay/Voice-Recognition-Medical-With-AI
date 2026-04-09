import json
import queue
import re
import sys
from difflib import get_close_matches
from pathlib import Path

import sounddevice as sd
import vosk


SAMPLE_RATE = 16000
AUDIO_QUEUE = queue.Queue()
BASE_DIR = Path(__file__).resolve().parent

# Replace this starter list with your pharmacy catalog (CSV/DB) later.
CANONICAL_MEDICINES = [
    "paracetamol",
    "dolo 650",
    "azithromycin",
    "amoxicillin",
    "cetirizine",
    "atorvastatin",
    "metformin",
    "omeprazole",
    "pantoprazole",
    "ibuprofen",
]

# Common pronunciation/spelling variants.
MEDICINE_ALIASES = {
    "dolo": "dolo 650",
    "dolo six fifty": "dolo 650",
    "asithromycin": "azithromycin",
    "azythromycin": "azithromycin",
    "metphormin": "metformin",
    "pan toprazole": "pantoprazole",
}

START_COMMANDS = {"start billing", "begin billing", "start bill"}
STOP_COMMANDS = {"stop billing", "end billing", "cancel billing"}
PRINT_COMMANDS = {"print bill", "finalize bill"}


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    AUDIO_QUEUE.put(bytes(indata))


def normalize_text(text):
    cleaned = re.sub(r"[^a-z0-9\\s]", " ", text.lower())
    return re.sub(r"\\s+", " ", cleaned).strip()


def mean_confidence(result_payload):
    words = result_payload.get("result", [])
    if not words:
        return 0.0
    return sum(word.get("conf", 0.0) for word in words) / len(words)


def resolve_medicine(spoken_text):
    text = normalize_text(spoken_text)
    if not text:
        return None

    if text in MEDICINE_ALIASES:
        return MEDICINE_ALIASES[text]

    if text in CANONICAL_MEDICINES:
        return text

    close = get_close_matches(text, CANONICAL_MEDICINES, n=1, cutoff=0.86)
    if close:
        return close[0]

    return None


def discover_model_path(model_choice):
    preferred = {
        "en-us": ["vosk-model-en-us-0.22", "vosk-model-small-en-us-0.15"],
        "en-in": ["vosk-model-en-in-0.5"],
    }

    folders = [p for p in BASE_DIR.iterdir() if p.is_dir()] if BASE_DIR.exists() else []
    names = {p.name: p for p in folders}

    for candidate in preferred.get(model_choice, []):
        if candidate in names:
            return names[candidate]

    prefixes = {
        "en-us": "vosk-model-en-us",
        "en-in": "vosk-model-en-in",
    }
    prefix = prefixes.get(model_choice)
    if prefix:
        matching = sorted([p for p in folders if p.name.startswith(prefix)])
        if matching:
            return matching[0]

    if "vosk-model-small-en-us-0.15" in names:
        return names["vosk-model-small-en-us-0.15"]

    available = sorted([p.name for p in folders])
    raise FileNotFoundError(
        f"No usable Vosk model found for '{model_choice}'. Available folders: {available}"
    )


def build_grammar_json():
    phrases = set(CANONICAL_MEDICINES)
    phrases.update(MEDICINE_ALIASES.keys())
    phrases.update(START_COMMANDS)
    phrases.update(STOP_COMMANDS)
    phrases.update(PRINT_COMMANDS)
    return json.dumps(sorted(phrases))


def main():
    choice = input("Choose model (en-us / en-in): ").strip().lower()
    if choice not in {"en-us", "en-in"}:
        print("Invalid model choice. Falling back to en-us.")
        choice = "en-us"

    try:
        model_path = discover_model_path(choice)
    except FileNotFoundError as err:
        print(err)
        sys.exit(1)

    print(f"Loading model from: {model_path}")
    model = vosk.Model(str(model_path))
    recognizer = vosk.KaldiRecognizer(model, SAMPLE_RATE, build_grammar_json())
    recognizer.SetWords(True)

    billing_active = False
    bill_items = []

    print("Always-on listening enabled.")
    print("Say 'start billing' to begin capture.")

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=4000,
        dtype="int16",
        channels=1,
        callback=audio_callback,
    ):
        try:
            while True:
                data = AUDIO_QUEUE.get()
                if not recognizer.AcceptWaveform(data):
                    continue

                payload = json.loads(recognizer.Result())
                text = normalize_text(payload.get("text", ""))
                if not text:
                    continue

                confidence = mean_confidence(payload)

                if not billing_active:
                    if text in START_COMMANDS and confidence >= 0.65:
                        billing_active = True
                        print("[STATE] Billing started")
                    continue

                if text in STOP_COMMANDS and confidence >= 0.60:
                    billing_active = False
                    print("[STATE] Billing stopped")
                    continue

                if text in PRINT_COMMANDS and confidence >= 0.60:
                    print("[BILL] Items captured:")
                    if bill_items:
                        for index, item in enumerate(bill_items, start=1):
                            print(f"{index}. {item}")
                    else:
                        print("(no medicines captured)")
                    bill_items.clear()
                    billing_active = False
                    print("[STATE] Billing closed and reset")
                    continue

                medicine = resolve_medicine(text)
                if medicine and confidence >= 0.55:
                    bill_items.append(medicine)
                    print(f"[MED] Added: {medicine}")
                else:
                    print("[SKIP] Ignored non-medicine or low-confidence speech")
        except KeyboardInterrupt:
            print("Stopped")


if __name__ == "__main__":
    main()
