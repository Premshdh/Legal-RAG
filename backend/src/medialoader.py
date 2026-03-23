import whisper
import tempfile
import os
from typing import Dict
from io import BytesIO

# === FFMPEG SETUP ===
current_dir = os.path.dirname(__file__)
ffmpeg_path = os.path.abspath(os.path.join(current_dir, "../ffmpeg/bin"))
os.environ["PATH"] = ffmpeg_path + os.pathsep + os.environ.get("PATH", "")

# === LOAD MODEL ONCE ===
model_path = os.path.abspath(os.path.join(current_dir, "../models/whisper/small.pt"))

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Whisper model not found at: {model_path}")

print(f"🔄 Loading Whisper model from {model_path}")
model = whisper.load_model(model_path)
print("✅ Whisper model loaded.")

def transcribe_audio(file_bytes: bytes, filename: str) -> Dict:
    """
    Transcribe audio content using Whisper and return text + metadata.
    """
    # Save to temporary file for Whisper
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[-1]) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        # Transcribe using Whisper
        result = model.transcribe(tmp_path)

        return {
            "text": result["text"],
            "metadata": {
                "source": filename,
                "type": "audio",
                "duration": round(result["segments"][-1]["end"], 2) if result.get("segments") else None,
                "format": filename.split(".")[-1],
                "transcriber": "openai/whisper-small"
            }
        }

    finally:
        # Clean up temp file
        os.remove(tmp_path)
