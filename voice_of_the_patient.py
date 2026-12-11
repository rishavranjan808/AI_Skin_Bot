import logging
import speech_recognition as sr
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def record_audio(file_path="patient_voice_test.wav", timeout=20, phrase_time_limit=15):

    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        logging.info("Adjusting for ambient noise...")
        recognizer.adjust_for_ambient_noise(source, duration=1)

        logging.info("Speak now...")
        audio_data = recognizer.listen(
            source, timeout=timeout, phrase_time_limit=phrase_time_limit
        )

        logging.info("Recording complete.")

    # Save microphone recording as WAV
    with open(file_path, "wb") as audio_file:
        audio_file.write(audio_data.get_wav_data())

    logging.info(f"Audio saved: {file_path}")

    return file_path


def transcribe_patient_voice(audio_filepath=None):

    # Record from microphone if no audio file is supplied
    if audio_filepath is None:
        audio_filepath = record_audio()

    groq_api_key = os.environ.get("GROQ_API_KEY")

    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    client = Groq(api_key=groq_api_key)

    with open(audio_filepath, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=audio_file, model=os.environ.get("WHISPER_MODEL", "whisper-large-v3")
        )

    logging.info("Transcription completed.")

    return transcription.text


if __name__ == "__main__":
    text = transcribe_patient_voice()
    print("\nPatient said:", text)
