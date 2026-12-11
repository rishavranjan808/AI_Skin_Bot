import base64
import os
from io import BytesIO

from dotenv import load_dotenv
from groq import Groq
from PIL import Image


load_dotenv()


def encode_image_for_groq(filepath):
    image = Image.open(filepath)
    image.thumbnail((512, 512))

    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=75)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def brain_of_the_doctor(patient_text, image_filepath=None):
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("Missing GROQ_API_KEY in .env or environment")

    if not image_filepath:
        raise ValueError("Groq vision requires an image. Please upload a skin image.")

    image_data = encode_image_for_groq(image_filepath)

    prompt = (
        "You are a knowledgeable, empathetic dermatologist speaking directly to a patient. "
        "Analyze the provided skin image alongside the patient's described symptoms to identify the most likely condition, explain what you see in plain language, and suggest a practical next step or when to see a doctor in person. "
        "Keep your response strictly to two or three natural, conversational sentences. "
        "Write in plain spoken English only, using periods and commas, with zero markdown, bullet points, asterisks, symbols, or emojis, as your words go straight to a voice synthesizer. "
        f"Patient text: {patient_text}"
    )

    client = Groq(api_key=groq_api_key)
    response = client.chat.completions.create(
        model=os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b"),
        max_completion_tokens=250,
        messages=[
            {
                "role": "system",
                "content": "You are a careful skin care assistant. Give general information, not a diagnosis.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}",
                        },
                    },
                ],
            },
        ],
    )

    return response.choices[0].message.content
