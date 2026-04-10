import queue
import sounddevice as sd
import numpy as np
import webrtcvad
from faster_whisper import WhisperModel
from difflib import get_close_matches
import collections

# =====================
# SETTINGS
# =====================

SAMPLE_RATE = 16000
FRAME_DURATION = 30  # ms (10, 20, or 30)
VAD_AGGRESSIVENESS = 2  # 0-3 (higher = stricter)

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

print("Select model:")
print("1. tiny (fast)")
print("2. base (recommended)")
print("3. small (better accuracy)")

choice = input("Enter choice: ").strip()

if choice == "1":
    model_size = "tiny.en"
elif choice == "3":
    model_size = "small.en"
else:
    model_size = "base.en"

print(f"Loading model: {model_size}")

model = WhisperModel(
    model_size,
    device="cpu",
    compute_type="int8"
)

vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
audio_queue = queue.Queue()

def audio_callback(indata, frames, time, status):
    audio_queue.put(bytes(indata))

frame_size = int(SAMPLE_RATE * FRAME_DURATION / 1000) * 2

def is_speech(frame):
    return vad.is_speech(frame, SAMPLE_RATE)

def match_medicine(text):
    text = text.lower().strip()
    match = get_close_matches(text, CANONICAL_MEDICINES, n=1, cutoff=0.75)
    return match[0] if match else None

print("🎤 Listening... Say medicine names")

buffer = b""
speech_frames = []
silence_counter = 0
MAX_SILENCE = 10  # frames

with sd.RawInputStream(
    samplerate=SAMPLE_RATE,
    blocksize=frame_size // 2,
    dtype='int16',
    channels=1,
    callback=audio_callback
):

    while True:
        data = audio_queue.get()
        buffer += data

        while len(buffer) >= frame_size:
            frame = buffer[:frame_size]
            buffer = buffer[frame_size:]

            if is_speech(frame):
                speech_frames.append(frame)
                silence_counter = 0
            else:
                silence_counter += 1

            if silence_counter > MAX_SILENCE and speech_frames:
                audio_data = b"".join(speech_frames)
                speech_frames = []

                audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

                segments, _ = model.transcribe(audio_np)

                for segment in segments:
                    text = segment.text.strip().lower()
                    if not text:
                        continue

                    print(f"[HEARD] {text}")

                    medicine = match_medicine(text)

                    if medicine:
                        print(f"[MED] Added: {medicine}")
                    else:
                        print("[SKIP] Not recognized")

                silence_counter = 0