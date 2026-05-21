import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from pathlib import Path
import docx
import openpyxl
import pptx
import pandas as pd
import base64
import json
from groq import Groq
from config import GROQ_API_KEY

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

groq_client = Groq(api_key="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")

# ─────────────────────────────────────────
# MAIN ROUTER
# ─────────────────────────────────────────

def extract_text(file_path: str, source_type: str) -> tuple[str, str]:
    """
    Returns (extracted_text, image_description)
    image_description is only filled for image/video types
    """
    path = Path(file_path)

    if source_type == "pdf":
        return extract_from_pdf(path), ""

    elif source_type in ["screenshot", "image"]:
        ocr_text = extract_from_image(path)
        description = describe_image(path)
        return ocr_text, description

    elif source_type == "document":
        return extract_from_docx(path), ""

    elif source_type == "spreadsheet":
        return extract_from_spreadsheet(path), ""

    elif source_type == "presentation":
        return extract_from_pptx(path), ""

    elif source_type in ["text", "code", "notebook"]:
        return path.read_text(encoding="utf-8", errors="ignore"), ""

    elif source_type == "voice":
        return extract_from_audio(path), ""

    elif source_type == "video":
        return extract_from_audio(path), ""

    else:
        return "", ""


# ─────────────────────────────────────────
# EXTRACTORS
# ─────────────────────────────────────────

def extract_from_pdf(path: Path) -> str:
    """Extract all text from all pages of a PDF."""
    try:
        doc = fitz.open(str(path))
        full_text = ""
        for page in doc:
            full_text += page.get_text()
        doc.close()
        return full_text.strip()
    except Exception as e:
        return f"PDF extraction failed: {str(e)}"


def extract_from_image(path: Path) -> str:
    """Run OCR on image to extract any text present."""
    try:
        img = Image.open(str(path))
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        return ""


def describe_image(path: Path) -> str:
    """
    Send image to Groq vision model.
    Returns a natural language description of what is in the image.
    This is what makes photos searchable even without text.
    """
    try:
        with open(path, "rb") as f:
            image_data = base64.standard_b64encode(f.read()).decode("utf-8")

        ext = path.suffix.lower().replace(".", "")
        media_type = f"image/{'jpeg' if ext in ['jpg', 'jpeg'] else ext}"

        response = groq_client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{image_data}"
                            }
                        },
                        {
                            "type": "text",
                             "text": """You are analyzing an image for JARVIS, a personal AI memory system.
Your description will be used to search this image later using natural language.
Be extremely specific and detailed.

Describe the following:

PEOPLE: Every person visible — approximate age, gender, skin tone, 
hair style, facial expression, body position, what they are doing.

OBJECTS: Every significant object — type, color, size, condition, 
brand if visible.

SETTING: Exact location type — home interior, temple, office, 
restaurant, outdoor park, street, beach, etc. 
Describe the background, furniture, architecture, decorations.

ACTIVITY: What is happening — celebration, prayer, work, eating, 
studying, playing, sleeping, ceremony, etc.

CULTURAL OR RELIGIOUS ELEMENTS: Any deities, religious symbols, 
rituals, traditional clothing, festival decorations, offerings, etc.
Name them specifically — do not just say 'traditional'.

COLORS AND ATMOSPHERE: Dominant colors, lighting conditions, 
time of day, mood of the image — joyful, peaceful, formal, casual.

TEXT: Any visible text, signs, labels, names, dates written anywhere.

CLOTHING: Describe every garment in detail — fabric type if guessable, 
color, pattern, style, accessories, jewelry with specific descriptions.

SPECIAL DETAILS: Anything unusual, unique, or noteworthy that would 
help someone find this image by describing it from memory.

Write in flowing paragraphs, not bullet points.
Be so specific that someone who has never seen this image 
could find it by describing what they remember about it."""
                        }
                    ]
                }
            ],
            max_tokens=500
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Image description failed: {str(e)}"


def extract_from_docx(path: Path) -> str:
    """Extract all text from a Word document."""
    try:
        doc = docx.Document(str(path))
        full_text = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                full_text.append(paragraph.text)
        # Also extract tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        full_text.append(cell.text)
        return "\n".join(full_text)
    except Exception as e:
        return f"DOCX extraction failed: {str(e)}"


def extract_from_spreadsheet(path: Path) -> str:
    """Extract all data from Excel or CSV files."""
    try:
        ext = path.suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(str(path))
        else:
            df = pd.read_excel(str(path))
        return df.to_string(index=False)
    except Exception as e:
        return f"Spreadsheet extraction failed: {str(e)}"


def extract_from_pptx(path: Path) -> str:
    """Extract all text from PowerPoint slides."""
    try:
        prs = pptx.Presentation(str(path))
        full_text = []
        for slide_num, slide in enumerate(prs.slides, 1):
            full_text.append(f"Slide {slide_num}:")
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    full_text.append(shape.text)
        return "\n".join(full_text)
    except Exception as e:
        return f"PPTX extraction failed: {str(e)}"


def extract_from_audio(path: Path) -> str:
    """
    Transcribe audio/video using Groq Whisper.
    Groq's Whisper is free and faster than OpenAI's.
    """
    try:
        with open(str(path), "rb") as audio_file:
            transcription = groq_client.audio.transcriptions.create(
                model="whisper-large-v3",
                file=audio_file,
                response_format="text"
            )
        return transcription.strip()
    except Exception as e:
        return f"Audio transcription failed: {str(e)}"