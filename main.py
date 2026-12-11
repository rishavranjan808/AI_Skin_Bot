import os
import re
import tempfile
import wave
from pathlib import Path
import numpy as np
import streamlit as st

from voice_of_the_patient import transcribe_patient_voice
from brain_of_the_doctor_groq import brain_of_the_doctor
from voice_of_the_doctor import convert_text_to_doctor_audio


st.set_page_config(page_title="AI Skin Specialist", page_icon="🩺", layout="wide")

st.title("🩺 AI Skin Specialist")
st.write("Describe your symptoms and upload an image for AI-assisted analysis.")

URGENT_KEYWORDS = [
    "trouble breathing",
    "difficulty breathing",
    "shortness of breath",
    "swelling of lip",
    "swelling of tongue",
    "throat swelling",
    "face swelling",
    "swollen face",
    "hives all over",
    "anaphylaxis",
    "angioedema",
    "skin peeling off",
    "skin falling off",
    "skin sloughing",
    "blisters in mouth",
    "blisters in my mouth",
    "sores in mouth",
    "blisters on lips",
    "blisters around eyes",
    "painful red eyes",
    "widespread blisters",
    "blisters all over",
    "stevens johnson",
    "toxic epidermal necrolysis",
    "spreading rapidly",
    "spreading very fast",
    "red streaks",
    "pus oozing",
    "oozing pus",
    "foul smell",
    "skin turning black",
    "black skin",
    "purple patches spreading",
    "severe pain",
    "extreme pain",
    "hot and swollen",
    "cellulitis",
    "necrotizing",
    "high fever",
    "chills and fever",
    "severe bleeding",
    "won't stop bleeding",
    "fainting",
    "passing out",
    "feeling dizzy and weak",
]

SILENCE_HALLUCINATIONS = {
    "you",
    "thank you",
    "thanks",
    "bye",
    "goodbye",
    "okay",
    "ok",
    "um",
    "uh",
}


def is_silent_wav(wav_path: str, rms_threshold: float = 250.0) -> bool:
    with wave.open(wav_path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        if not frames:
            return True
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return True
        rms = float(np.sqrt(np.mean(samples**2)))
        return rms < rms_threshold


def is_unclear_transcript(text: str) -> bool:
    if not text or not text.strip():
        return True
    normalized = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if normalized in SILENCE_HALLUCINATIONS:
        return True
    return len(normalized.split()) < 2


def has_urgent_symptoms(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in URGENT_KEYWORDS)


def sanitize_for_speech(text: str) -> str:
    if not text or not text.strip():
        return (
            "I could not generate a clear spoken summary from this image and note. "
            "Please try again or consult a healthcare professional in person."
        )

    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    cleaned = re.sub(r"[*_`#~>|]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned or (
        "Please consult a healthcare professional for a proper in-person skin evaluation."
    )


# Patient microphone input
st.subheader("1. Describe your symptoms")
audio_value = st.audio_input("Record your symptoms", sample_rate=16000)

# Skin image input
st.subheader("2. Upload a skin image")
image_file = st.file_uploader("Choose a skin image", type=["jpg", "jpeg", "png"])

if st.button("Analyse", type="primary"):
    if audio_value is None:
        st.error("Please record your symptoms.")
        st.stop()

    if image_file is None:
        st.error("Please upload a skin image.")
        st.stop()

    audio_path = None
    image_path = None

    try:
        with st.spinner("Analysing your symptoms..."):
            # Save microphone recording
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_temp:
                audio_temp.write(audio_value.getvalue())
                audio_path = audio_temp.name

            # Guardrail 1A: Catch silent / near-silent audio before calling STT
            if is_silent_wav(audio_path):
                st.warning(
                    "No speech was detected in your recording. Please speak clearly into your microphone and try again."
                )
                st.stop()

            # Save image
            with tempfile.NamedTemporaryFile(
                suffix=Path(image_file.name).suffix, delete=False
            ) as image_temp:
                image_temp.write(image_file.getvalue())
                image_path = image_temp.name

            # Step 1: Transcribe patient voice
            patient_text = transcribe_patient_voice(audio_path)

            # Guardrail 1B: Catch empty or 1-word Whisper hallucinations
            if is_unclear_transcript(patient_text):
                st.warning(
                    "I couldn't catch clear speech from your recording. Please speak clearly and try again."
                )
                st.stop()

            st.subheader("Patient symptoms")
            st.write(patient_text)

            # Guardrail 2: Urgent red-flag check
            if has_urgent_symptoms(patient_text):
                st.error(
                    "Your description mentions symptoms that may need urgent medical attention "
                    "Please seek immediate in-person medical care or emergency services."
                )
                st.stop()

            # Step 2: AI skin analysis
            doctor_text = sanitize_for_speech(
                brain_of_the_doctor(
                    patient_text=patient_text,
                    image_filepath=image_path,
                )
            )

            st.subheader("AI Doctor's Analysis")
            st.write(doctor_text)

            # Step 3: Generate doctor's voice
            doctor_audio = convert_text_to_doctor_audio(doctor_text)

            st.subheader("Listen to the response")
            st.audio(doctor_audio)

    except Exception as e:
        st.error(f"Analysis failed: {str(e)}")

    finally:
        for path in [audio_path, image_path]:
            if path and os.path.exists(path):
                os.remove(path)
