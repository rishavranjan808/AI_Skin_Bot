import os
import platform
import re
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from deepgram import DeepgramClient

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DOCTOR_AUDIO = BASE_DIR / "doctor_response.wav"

_deepgram_client = None


def get_deepgram_client() -> DeepgramClient:
    global _deepgram_client
    if _deepgram_client is None:
        api_key = os.environ.get("DEEPGRAM_API_KEY")
        if not api_key:
            raise ValueError("Missing DEEPGRAM_API_KEY in .env or environment")
        _deepgram_client = DeepgramClient(api_key=api_key)
    return _deepgram_client


def _prep_text_for_tts(text: str, max_chars: int = 500) -> str:
    # Collapse extra whitespace and guard against overly long replies
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    # Trim cleanly at a sentence boundary if possible
    clipped = cleaned[:max_chars]
    last_period = max(clipped.rfind("."), clipped.rfind("!"), clipped.rfind("?"))
    return clipped[: last_period + 1].strip() if last_period > 80 else clipped.strip()


def convert_text_to_doctor_audio(text) -> bytes:
    spoken_text = _prep_text_for_tts(text)
    if not spoken_text:
        raise ValueError("Cannot convert empty text to speech.")

    client = get_deepgram_client()
    audio = client.speak.v1.audio.generate(
        text=spoken_text,
        model=os.environ.get("DEEPGRAM_TTS_MODEL", "aura-2-thalia-en"),
        encoding="linear16",
        container="wav",
        sample_rate=16000,
    )

    return b"".join(chunk for chunk in audio if chunk)


def play_audio(audio_filepath):
    filepath_str = str(audio_filepath)
    system = platform.system()

    if system == "Darwin":
        subprocess.run(["afplay", filepath_str], check=False)
    elif system == "Windows":
        os.startfile(filepath_str)
    else:
        subprocess.run(["xdg-open", filepath_str], check=False)
