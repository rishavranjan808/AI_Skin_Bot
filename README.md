# DermaVoice

**A multimodal AI skin-health assistant that listens, sees, and responds.**

DermaVoice is a voice-enabled AI skin-health assistant that combines speech recognition, vision-language models, and text-to-speech to create a conversational skin assessment experience.

Instead of relying on text prompts alone, DermaVoice allows users to describe their symptoms through a microphone and provide an image of the affected skin area. The system processes both inputs together, generates an AI-assisted explanation, and delivers the response through natural-sounding speech.

The goal is to make AI-assisted skin information more accessible through natural human interaction — without requiring users to navigate complex medical interfaces.

> A voice is the input. Vision provides context. AI connects the two. Speech delivers the response.

## What it does

Traditional image-based skin analysis systems focus primarily on visual input. But an image alone cannot communicate everything about a patient's experience.

DermaVoice combines two complementary information sources:

- **Visual context:** A skin photograph provides visual information about the affected area.
- **Patient context:** Spoken symptoms provide additional information such as discomfort, itching, duration, and other observations.

The system combines these inputs to generate a conversational response with general information and suggested next steps.

## How it works

The application follows a three-stage multimodal inference pipeline.

### 1. Voice → Text

The user describes their symptoms through the microphone.

- Captures audio directly through the Streamlit interface.
- Uses Groq Whisper (`whisper-large-v3`) for speech-to-text transcription.
- Validates the recording to catch silent audio and unclear or potentially hallucinated transcripts.

### 2. Image + Symptoms → AI Analysis

The transcribed symptoms and skin photograph are passed together to a vision-capable LLM.

- Resizes and encodes the image before inference.
- Processes visual and textual context in a single multimodal request.
- Uses Groq API for model inference.
- Generates a short, conversational response in plain language.
- Provides general skin-health information rather than a medical diagnosis.

### 3. AI Response → Voice

The generated response is converted into speech.

- Uses Deepgram's text-to-speech API.
- Generates natural-sounding audio.
- Returns the spoken response directly through the application interface.

## Safety and Input Guardrails

A healthcare-oriented AI application needs to account for more than successful model inference.

DermaVoice implements several input-level safeguards:

| Guardrail | Purpose |
|---|---|
| Audio validation | Detects empty or near-silent recordings using RMS amplitude. |
| Transcript validation | Rejects empty, unclear, and short speech-recognition outputs. |
| Urgent symptom screening | Checks patient descriptions against a predefined set of red-flag keywords. |
| Speech sanitization | Removes Markdown and formatting that could interfere with speech generation. |
| Temporary file cleanup | Deletes temporary audio and image files after processing. |

**Important:** Urgent symptom screening is a keyword-based safeguard, not a clinically validated triage system. It is not a substitute for medical assessment.

## Architecture

```text
                 USER
                   |
          +--------+--------+
          |                 |
     Microphone         Skin Image
          |                 |
          v                 v
     Streamlit          Image Input
      Audio Input           |
          |                 v
          v            Image Processing
    Groq Whisper       Resize + Base64
          |                 |
          v                 |
    Speech-to-Text          |
          |                 |
          v                 |
   Transcript Validation    |
          |                 |
          +--------+--------+
                   |
                   v
          Urgent Symptom Check
                   |
                   v
          Multimodal Inference
                   |
              Groq API
                   |
           Vision-Language LLM
                   |
                   v
          Conversational Response
                   |
                   v
            Deepgram TTS
                   |
                   v
             Audio Output
                   |
                   v
                 USER
```

## Technology Stack

| Component | Technology |
|---|---|
| Application interface | Streamlit |
| Programming language | Python |
| Speech recognition | Groq Whisper |
| Multimodal inference | Groq API + vision-language model |
| Image processing | Pillow |
| Text-to-speech | Deepgram |
| Audio processing | Python SpeechRecognition, NumPy |
| Configuration | Python dotenv |
| Environment management | Python virtual environments |

## Project Structure

```text
AI_Skin_Bot/
│
├── main.py
│   Main Streamlit application
│   Audio capture, image input, validation,
│   orchestration, and response handling
│
├── brain_of_the_doctor_groq.py
│   Multimodal inference
│   Image encoding, prompt construction,
│   and vision-language model interaction
│
├── voice_of_the_patient.py
│   Patient speech transcription
│   Groq Whisper integration
│
├── voice_of_the_doctor.py
│   Text-to-speech generation
│   Deepgram integration
│
├── requirements.txt
│   Python dependencies
│
├── .gitignore
│
└── README.md
```

## Running Locally

### Prerequisites

- Python 3.10+
- Groq API key
- Deepgram API key
- Working microphone
- Internet connection

### 1. Clone the repository

```bash
git clone https://github.com/rishavranjan808/AI_Skin_Bot.git

cd AI_Skin_Bot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
DEEPGRAM_API_KEY=your_deepgram_api_key

GROQ_MODEL=your_supported_vision_model
WHISPER_MODEL=whisper-large-v3
DEEPGRAM_TTS_MODEL=aura-2-thalia-en
```

The model variables can be adjusted according to the models available to your API account.

Never commit your `.env` file or expose API keys in source code.

### 5. Launch the application

```bash
streamlit run main.py
```

The application will open in your browser.

## Engineering Considerations

A few implementation decisions are particularly important:

**Multimodal context**

The system does not treat image analysis and symptom interpretation as independent tasks. Both are supplied to the vision-language model in the same inference request, allowing the model to consider the patient's description alongside the image.

**Input validation before inference**

Audio validation and transcript checks happen before expensive model calls. This prevents silent recordings and unclear speech from unnecessarily triggering downstream inference.

**Separation of responsibilities**

Speech recognition, multimodal reasoning, and speech generation are implemented in separate Python modules. This keeps the application orchestration separate from individual service integrations.

**Temporary resource management**

Audio and image inputs are written to temporary files for processing and cleaned up after the request.

## Limitations and Future Development

DermaVoice is an evolving prototype. Potential areas of development include:

- Multilingual speech recognition and spoken responses.
- Conversation memory and longitudinal symptom tracking.
- Structured clinical history collection.
- Retrieval-augmented generation using trusted dermatology resources.
- More comprehensive safety guardrails and uncertainty handling.
- Model evaluation using curated image and symptom test cases.
- Latency monitoring, inference tracing, and structured error reporting.
- Deployment with production-grade privacy and security controls.

## Medical Disclaimer

DermaVoice is an experimental AI-assisted skin-health information tool developed for educational and engineering purposes.

It is not a medical device, does not provide clinical diagnoses, and must not be used as a replacement for a qualified dermatologist or healthcare professional. AI-generated responses may be inaccurate. Seek professional medical attention for concerning or worsening symptoms, and emergency care when appropriate.

## Author

**Rishav Ranjan**

MSc Artificial Intelligence | AI/ML Engineering

- GitHub: https://github.com/rishavranjan808
- LinkedIn: https://www.linkedin.com/in/rishav-ranjan/

---

*Built to explore multimodal AI, speech interfaces, vision-language models, and responsible AI-assisted healthcare experiences.*
