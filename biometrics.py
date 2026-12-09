import base64
import tempfile
import os
from fastapi import FastAPI
from pydantic import BaseModel
from deepface import DeepFace

app = FastAPI()

class CompareRequest(BaseModel):
    document_base64: str
    selfie_base64: str

def save_temp_image(b64_str: str) -> str:
    if "," in b64_str:
        b64_str = b64_str.split(",")[1]
    img_data = base64.b64decode(b64_str)
    fd, path = tempfile.mkstemp(suffix=".jpg")
    with os.fdopen(fd, 'wb') as tmp:
        tmp.write(img_data)
    return path

@app.post("/verify-face")
def verify_face(req: CompareRequest):
    if not req.document_base64 or not req.selfie_base64:
        return {
            "status": "NO_SELFIE",
            "match": False,
            "similarity_percent": 0,
            "reason": "Не передано фото паспорта или селфи"
        }

    doc_path = save_temp_image(req.document_base64)
    selfie_path = save_temp_image(req.selfie_base64)

    try:
        # Используем легкую и точную модель Facenet512 с детектором opencv
        result = DeepFace.verify(
            img1_path=doc_path,
            img2_path=selfie_path,
            model_name="Facenet512",
            detector_backend="opencv",
            enforce_detection=True
        )
        
        # Переводим косинусное расстояние в понятный процент схожести
        distance = result.get("distance", 1.0)
        threshold = result.get("threshold", 0.30)
        
        if distance <= threshold:
            similarity = round(75 + (1 - distance / threshold) * 25, 1)
        else:
            similarity = round(max(0, (1 - distance) * 75), 1)

        is_match = bool(result.get("verified", False))

        return {
            "status": "MATCH" if is_match else "SELFIE_MISMATCH",
            "match": is_match,
            "similarity_percent": similarity,
            "reason": "Лицо на селфи совпадает с фото в паспорте" if is_match else "КРИТИЧЕСКИЙ РИСК: Лица на паспорте и селфи принадлежат разным людям (SELFIE_MISMATCH)"
        }

    except ValueError as e:
        return {
            "status": "FACE_NOT_DETECTED",
            "match": False,
            "similarity_percent": 0,
            "reason": "Не удалось распознать лицо на одном из фото (плохое освещение, перекрытие или размытие)"
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "match": False,
            "similarity_percent": 0,
            "reason": f"Ошибка обработки фото: {str(e)}"
        }
    finally:
        if os.path.exists(doc_path):
            os.remove(doc_path)
        if os.path.exists(selfie_path):
            os.remove(selfie_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
