import sounddevice as sd
import queue
import vosk
import json
from pathlib import Path
import sys

q = queue.Queue()

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "vosk_models"


def available_model_dirs():
    if not MODELS_DIR.exists():
        return []
    return sorted([p.name for p in MODELS_DIR.iterdir() if p.is_dir()])


def resolve_model_path(model_choice):
    candidates = {
        "en-us": ["vosk-model-en-us-0.22", "vosk-model-small-en-us-0.15"],
        "en-in": ["vosk-model-en-in-0.5"],
        "hi": ["vosk-model-hi-0.22"],
    }

    for model_name in candidates.get(model_choice, []):
        path = MODELS_DIR / model_name
        if path.is_dir():
            return path
        
    prefix_map = {
        "en-us": "vosk-model-en-us",
        "en-in": "vosk-model-en-in",
        "hi": "vosk-model-hi",
    }
    prefix = prefix_map.get(model_choice)
    if prefix:
        matches = sorted([p for p in MODELS_DIR.glob(f"{prefix}*") if p.is_dir()])
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"No model folder found for '{model_choice}'. Available folders: {available_model_dirs()}"
    )

def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    q.put(bytes(indata))

model_choice = input("Choose model (en-us / en-in / hi): ").strip().lower()
if model_choice not in {"en-us", "en-in", "hi"}:
    print("Invalid choice, defaulting to English US")
    model_choice = "en-us"

try:
    model_path = resolve_model_path(model_choice)
except FileNotFoundError as e:
    print(f"Failed to resolve model path: {e}")
    sys.exit(1)

try:
    model = vosk.Model(str(model_path))
    print(f"Model loaded successfully: {model_choice} -> {model_path}")
except Exception as e:
    print(f"Failed to load model '{model_choice}' at: {model_path}")
    print(f"Loader error: {e}")
    print("Trying fallback small English model...")

    try:
        fallback_path = resolve_model_path("en-us")
        model = vosk.Model(str(fallback_path))
        print(f"Fallback model loaded successfully: {fallback_path}")
    except Exception as e2:
        print("Failed to load fallback model too. Check paths, permissions, and model integrity.")
        print(f"Fallback loader error: {e2}")
        raise e2

rec = vosk.KaldiRecognizer(model, 16000)

with sd.RawInputStream(samplerate=16000, blocksize=4000, dtype='int16',
                       channels=1, callback=audio_callback):
    print("Listening... Press Ctrl+C to stop")
    try:
        while True:
            data = q.get()
            if rec.AcceptWaveform(data):
                result = rec.Result()
                text = json.loads(result).get("text", "")
                if text:
                    print("🗣️:", text)
            else:
                partial = rec.PartialResult()
                print(json.loads(partial)["partial"], end="\r")
    except KeyboardInterrupt:
        print("\nStopped")

