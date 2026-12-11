import streamlit as st
import tempfile
import os
from pathlib import Path

from voice_of_the_patient import transcribe_patient_voice
from brain_of_the_doctor_groq import brain_of_the_doctor
from voice_of_the_doctor import convert_text_to_doctor_audio


st.set_page_config(page_title="AI Skin Specialist", page_icon="🩺", layout="wide")

st.title("🩺 AI Skin Specialist")
st.write("Describe your symptoms and provide an image for AI-assisted analysis.")

# Patient microphone input
st.subheader("1. Describe your symptoms")

audio_value = st.audio_input("Record your symptoms", sample_rate=16000)

# Skin image input
st.subheader("2. Upload a skin image")

image_file = st.file_uploader("Choose a skin image", type=["jpg", "jpeg", "png"])

# Optional video input
video_file = st.file_uploader(
    "Alternatively, upload a skin video", type=["mp4", "mov", "avi"]
)

if st.button("Analyse", type="primary"):
    if audio_value is None:
        st.error("Please record your symptoms.")
        st.stop()

    if image_file is None and video_file is None:
        st.error("Please provide a skin image or video.")
        st.stop()

    try:
        with st.spinner("Analysing your symptoms..."):
            # Save microphone recording
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_temp:
                audio_temp.write(audio_value.getvalue())
                audio_path = audio_temp.name

            # Save image
            image_path = None
            if image_file:
                with tempfile.NamedTemporaryFile(
                    suffix=Path(image_file.name).suffix, delete=False
                ) as image_temp:
                    image_temp.write(image_file.getvalue())
                    image_path = image_temp.name

            # Save video
            video_path = None
            if video_file:
                with tempfile.NamedTemporaryFile(
                    suffix=Path(video_file.name).suffix, delete=False
                ) as video_temp:
                    video_temp.write(video_file.getvalue())
                    video_path = video_temp.name

            # Step 1: Transcribe patient voice
            patient_text = transcribe_patient_voice(audio_path)

            st.subheader("Patient symptoms")
            st.write(patient_text)

            # Step 2: AI skin analysis
            doctor_text = brain_of_the_doctor(
                patient_text=patient_text,
                image_filepath=image_path,
                video_filepath=video_path,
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
        for path in [audio_path, image_path, video_path]:
            if path and os.path.exists(path):
                os.remove(path)
