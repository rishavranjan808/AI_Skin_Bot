import base64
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


st.set_page_config(
    page_title="AI Skin Specialist",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      [data-testid="stSidebar"],
      [data-testid="collapsedControl"] {
        display: none !important;
      }
      .stApp {
        background: radial-gradient(circle at top right, rgba(124, 58, 237, 0.12), transparent 40%),
                    radial-gradient(circle at top left, rgba(59, 130, 246, 0.12), transparent 40%),
                    #090d16;
      }
      .top-banner {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 1rem 1.25rem;
        border-radius: 14px;
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        margin-bottom: 1.25rem;
      }
      .status-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
      }
      .pill {
        font-size: 0.8rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(96, 165, 250, 0.35);
        color: #bfdbfe;
      }
      .pill-purple {
        background: rgba(124, 58, 237, 0.16);
        border: 1px solid rgba(167, 139, 250, 0.4);
        color: #ddd6fe;
      }
      .orb-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 1.25rem 0 1rem 0;
      }
      .voice-orb {
        width: 148px;
        height: 148px;
        border-radius: 50%;
        background: radial-gradient(
          circle at 45% 42%,
          #e0f2fe 0%,
          #60a5fa 32%,
          #4f46e5 65%,
          rgba(168, 85, 247, 0.25) 85%,
          transparent 100%
        );
        box-shadow:
          0 0 36px rgba(96, 165, 250, 0.5),
          0 0 0 6px rgba(168, 85, 247, 0.25),
          0 0 0 12px rgba(59, 130, 246, 0.1);
        animation: pulseOrb 3.2s ease-in-out infinite;
        margin-bottom: 0.85rem;
      }
      @keyframes pulseOrb {
        0%, 100% { transform: scale(0.97); opacity: 0.92; }
        50% { transform: scale(1.03); opacity: 1; }
      }
      .orb-label {
        font-size: 0.95rem;
        font-weight: 600;
        color: #e2e8f0;
        letter-spacing: 0.02em;
      }
      .orb-sub {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 0.15rem;
      }
      .disclaimer-box {
        margin-top: 1rem;
        padding: 0.7rem 1rem;
        border-radius: 10px;
        background: rgba(17, 24, 39, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.16);
        color: #94a3b8;
        font-size: 0.82rem;
        text-align: center;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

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


def render_fixed_image_box(
    image_bytes: bytes, mime_type: str, height_px: int = 210, fit: str = "cover"
) -> None:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    st.markdown(
        f"""
        <div style="
            width: 100%;
            height: {height_px}px;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(9, 13, 22, 0.7);
            display: flex;
            align-items: center;
            justify-content: center;
        ">
          <img
            src="data:{mime_type};base64,{b64}"
            style="
              width: 100%;
              height: 100%;
              object-fit: {fit};
              display: block;
            "
          />
        </div>
        """,
        unsafe_allow_html=True,
    )


# Top header banner
st.markdown(
    """
    <div class="top-banner">
      <div>
        <h2 style="margin: 0; padding: 0;">🩺 AI Skin Specialist</h2>
        <div style="color: #94a3b8; font-size: 0.9rem;">
          Describe your symptoms and upload an image for AI-assisted analysis.
        </div>
      </div>
      <div class="status-row">
        <span class="pill">Voice &amp; Vision Ready</span>
        <span class="pill pill-purple">AI Screening Tool</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Main two-column input layout
left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("1. Voice Analysis & Consultation")
        st.markdown(
            """
            <div class="orb-container">
              <div class="voice-orb"></div>
              <div class="orb-label">Voice Input Ready</div>
              <div class="orb-sub">Record your symptoms below</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        audio_value = st.audio_input("Record your symptoms", sample_rate=16000)

with right_col:
    with st.container(border=True):
        st.subheader("2. Skin Photo Input")
        image_file = st.file_uploader(
            "Choose a skin image", type=["jpg", "jpeg", "png"]
        )
        if image_file is not None:
            mime = image_file.type or "image/jpeg"
            render_fixed_image_box(
                image_file.getvalue(), mime, height_px=210, fit="cover"
            )
            st.caption(f"Uploaded: {image_file.name}")
        else:
            st.markdown(
                """
                <div style="
                    width: 100%;
                    height: 210px;
                    border-radius: 12px;
                    border: 1px dashed rgba(148, 163, 184, 0.28);
                    background: rgba(9, 13, 22, 0.45);
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: #94a3b8;
                    font-size: 0.9rem;
                    padding: 1rem;
                    text-align: center;
                ">
                  Upload a clear JPG, JPEG, or PNG photo of the affected skin area.
                </div>
                """,
                unsafe_allow_html=True,
            )

st.write("")
analyse_clicked = st.button("✨ Analyse", type="primary", use_container_width=True)

if analyse_clicked:
    if audio_value is None:
        st.error("Please record your symptoms.")
        st.stop()

    if image_file is None:
        st.error("Please upload a skin image.")
        st.stop()

    audio_path = None
    image_path = None
    status_box = st.empty()

    try:
        status_box.markdown(
            """
            <div style="
                margin-top: 0.75rem;
                padding: 1rem 1.25rem;
                border-radius: 14px;
                background: rgba(59, 130, 246, 0.12);
                border: 1px solid rgba(96, 165, 250, 0.45);
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
            ">
              <div>
                <div style="font-weight: 600; color: #e0f2fe; font-size: 1rem;">
                  ✨ Analysing voice &amp; skin photo...
                </div>
                <div style="color: #94a3b8; font-size: 0.85rem;">
                  Transcribing your voice note, examining the image, and preparing audio.
                </div>
              </div>
              <span class="pill pill-purple">Analysing</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Save microphone recording
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_temp:
            audio_temp.write(audio_value.getvalue())
            audio_path = audio_temp.name

        # Guardrail 1A: Catch silent / near-silent audio before calling STT
        if is_silent_wav(audio_path):
            status_box.empty()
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
            status_box.empty()
            st.warning(
                "I couldn't catch clear speech from your recording. Please speak clearly and try again."
            )
            st.stop()

        # Guardrail 2: Urgent red-flag check
        if has_urgent_symptoms(patient_text):
            status_box.empty()
            st.divider()
            st.subheader("Patient symptoms")
            st.write(patient_text)
            st.error(
                "Your description mentions symptoms that may need urgent medical attention. "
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

        # Step 3: Generate doctor's voice before showing output
        doctor_audio = convert_text_to_doctor_audio(doctor_text)

        # Clear "Analysing..." banner and render text + auto-playing audio together
        status_box.empty()
        st.divider()
        st.subheader("Patient symptoms")
        st.write(patient_text)

        st.subheader("AI Doctor's Analysis")
        st.write(doctor_text)

        st.subheader("Listen to the response")
        st.audio(doctor_audio, autoplay=True)

    except Exception as e:
        status_box.empty()
        st.error(f"Analysis failed: {str(e)}")

    finally:
        for path in [audio_path, image_path]:
            if path and os.path.exists(path):
                os.remove(path)

st.markdown(
    """
    <div class="disclaimer-box">
      AI Screening Tool • Not a substitute for a professional medical diagnosis.
    </div>
    """,
    unsafe_allow_html=True,
)
