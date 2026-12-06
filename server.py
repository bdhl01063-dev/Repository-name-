import base64
import io
import json
import os
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel

API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=API_KEY) if API_KEY else None

app = FastAPI(title="Scrap2Invention AI Backend", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImageBase64Request(BaseModel):
    image_base64: Optional[str] = None
    image: Optional[str] = None
    notes: Optional[str] = ""


SYSTEM_PROMPT = """
أنت مهندس ابتكار وإعادة تدوير خبير في مشروع Scrap2Invention.
انظر إلى صورة الخردوات أو المواد المستعملة المرفقة، وحدد المواد الظاهرة بدقة، ثم اقترح أفكار مشاريع أو اختراعات عملية وقابلة للتنفيذ بأدوات بسيطة.
أجب باللغة العربية بأسلوب واضح ومباشر، والتزم بالبنية المطلوبة بدقة.
"""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "detected_materials": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "المواد أو القطع الظاهرة في الصورة",
        },
        "inventions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING"},
                    "difficulty": {"type": "STRING"},
                    "estimated_cost": {"type": "STRING"},
                    "steps": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                    },
                },
                "required": ["title", "difficulty", "estimated_cost", "steps"],
            },
        },
    },
    "required": ["detected_materials", "inventions"],
}


def analyze_image_bytes(image_bytes: bytes, notes: str = "") -> dict:
    """إرسال الصورة إلى نموذج Gemini وإرجاع نتيجة مهيكلة"""
    if client is None:
        return {
            "status": "error",
            "message": "مفتاح GEMINI_API_KEY غير مضبوط في متغيرات البيئة على الخادم",
        }

    img = Image.open(io.BytesIO(image_bytes))
    img.thumbnail((1280, 1280))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    processed_bytes = buf.getvalue()

    user_text = "حلل هذه الصورة واقترح مشاريع مفيدة من الخردوات الموجودة."
    if notes:
        user_text += f"\nملاحظات إضافية من المستخدم: {notes}"

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=processed_bytes, mime_type="image/jpeg"),
            user_text,
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0.4,
        ),
    )

    parsed = json.loads(response.text or "{}")
    return {
        "status": "success",
        "detected_materials": parsed.get("detected_materials", []),
        "inventions": parsed.get("inventions", []),
    }


@app.get("/")
@app.get("/health")
@app.get("/status")
def health_check():
    return {
        "status": "ok",
        "available": True,
        "ai_enabled": bool(API_KEY),
        "message": "الخادم متصل وجاهز للعمل",
    }


@app.post("/analyze")
@app.post("/api/analyze")
async def analyze_multipart(
    file: Optional[UploadFile] = File(default=None),
    image: Optional[UploadFile] = File(default=None),
    notes: Optional[str] = Form(default=""),
):
    uploaded = file or image
    if uploaded is None:
        return {"status": "error", "message": "لم يتم إرسال صورة"}

    raw_bytes = await uploaded.read()
    return analyze_image_bytes(image_bytes=raw_bytes, notes=notes or "")


@app.post("/analyze-base64")
async def analyze_base64(payload: ImageBase64Request):
    raw_b64 = payload.image_base64 or payload.image
    if not raw_b64:
        return {"status": "error", "message": "لم يتم إرسال صورة بصيغة Base64"}

    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]

    decoded_bytes = base64.b64decode(raw_b64)
    return analyze_image_bytes(image_bytes=decoded_bytes, notes=payload.notes or "")
