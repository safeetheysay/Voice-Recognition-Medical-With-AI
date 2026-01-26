import json
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer

MODEL_PATH = r"E:\Laptop Data\Cloned\Voice-Recognition-Medical-With-AI\vosk-model-small-en-us-0.15"

q = queue.Queue()

def callback(indata, frames, time, status):
    q.put(bytes(indata))

print("Loading model...")
model = Model(MODEL_PATH)
recognizer = KaldiRecognizer(model, 16000)

print("🎤 Speak now (Ctrl+C to stop)")

with sd.RawInputStream(
    samplerate=16000,
    blocksize=8000,
    dtype="int16",
    channels=1,
    callback=callback
):
    while True:
        data = q.get()
        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            if result.get("text"):
                print("🗣️", result["text"])
