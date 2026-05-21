import json
from groq import Groq
from config import GROQ_API_KEY

groq_client = Groq(api_key=GROQ_API_KEY)

EXTRACTION_PROMPT = """You are the intelligence engine of JARVIS, a personal AI memory operating system.

Analyze the following text extracted from a personal document and extract structured information.

Return ONLY a valid JSON object with exactly these fields — no explanation, no markdown, no extra text:

{{
  "memory_type": "one of: bill, medical, resume, task, contact, receipt, note, document, code, spreadsheet, presentation, image, voice_note",
  "context_date": "the date the content is ABOUT in YYYY-MM-DD format, or null if not found",
  "summary": "one clear specific sentence describing what this memory is",
  "entities": {{
    "names": ["list of people mentioned"],
    "amounts": ["list of monetary values with currency symbol"],
    "dates": ["list of all dates found in original format"],
    "places": ["list of locations, cities, addresses"],
    "organizations": ["list of companies, hospitals, banks, colleges"],
    "medicines": ["list of drugs or prescriptions if medical"],
    "deadlines": ["list of due dates or deadlines"],
    "contact_info": ["phone numbers, emails, addresses"]
  }},
  "auto_tags": ["3 to 5 single word relevant tags"],
  "importance": "high, medium, or low based on urgency and sensitivity",
  "language": "primary language of the document"
}}

Document text:
{text}

Image description (if available):
{image_description}
"""

def extract_entities(extracted_text: str, image_description: str = "") -> dict:
    """
    Send extracted text to Groq and get structured entities back.
    This is the core intelligence of JARVIS.
    """
    # If no text and no image description, return defaults
    if not extracted_text and not image_description:
        return get_default_entities()

    # Use image description if no text
    content = extracted_text if extracted_text else image_description

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise data extraction engine. Always return valid JSON only. No markdown, no explanation."
                },
                {
                    "role": "user",
                    "content": EXTRACTION_PROMPT.format(
                        text=content[:3000],
                        image_description=image_description[:500]
                    )
                }
            ],
            max_tokens=1000,
            temperature=0.1
        )

        raw = response.choices[0].message.content.strip()

        # Clean response if model adds markdown
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        return json.loads(raw)

    except json.JSONDecodeError:
        return get_default_entities()
    except Exception as e:
        return get_default_entities()


def get_default_entities() -> dict:
    """Returns empty entity structure when extraction fails."""
    return {
        "memory_type": "note",
        "context_date": None,
        "summary": "Unable to extract summary",
        "entities": {
            "names": [],
            "amounts": [],
            "dates": [],
            "places": [],
            "organizations": [],
            "medicines": [],
            "deadlines": [],
            "contact_info": []
        },
        "auto_tags": [],
        "importance": "low",
        "language": "english"
    }


def generate_answer(query: str, memories: list) -> str:
    """
    Given a user query and list of relevant memories,
    generate a natural language answer.
    Used by the search engine in Week 2.
    """
    if not memories:
        return "I could not find any relevant memories for your query."

    memory_context = ""
    for i, memory in enumerate(memories, 1):
        memory_context += f"""
Memory {i}:
Type: {memory.get('memory_type', 'unknown')}
Date: {memory.get('context_date', 'unknown')}
Summary: {memory.get('summary', '')}
Content: {memory.get('extracted_text', '')[:500]}
---"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": """You are JARVIS, a personal AI memory assistant. 
Answer the user's question using only the provided memories.
Be specific, concise, and cite which memory you used.
If the answer is not in the memories, say so clearly."""
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nRelevant memories:\n{memory_context}"
                }
            ],
            max_tokens=500,
            temperature=0.3
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Answer generation failed: {str(e)}"