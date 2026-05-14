from fastapi import FastAPI
from pydantic import BaseModel
from cv.face import detect_face
from cv.ear import extract_ear, extract_ear_landmarks, measure_ear
from cv.piercing import detect_piercing
from cv.validation import validate_position
from cv.symmetry import mirror_point
import base64, cv2, numpy as np

app = FastAPI()

class ScanPayload(BaseModel):
    image: str
    ear_side: str
    selected_point: dict

def decode_image(b64):
    data = base64.b64decode(b64.split(",")[1])
    img = np.frombuffer(data, np.uint8)
    return cv2.imdecode(img, cv2.IMREAD_COLOR)

@app.post("/scan-ear")
def scan_ear(payload: ScanPayload):
    img = decode_image(payload.image)
    face_box = detect_face(img)
    ear = extract_ear(img, face_box, payload.ear_side)

    landmarks = extract_ear_landmarks(ear)
    ear_h, ear_w = measure_ear(landmarks)
    piercing = detect_piercing(ear)
    
    validation = validate_position(payload.selected_point, landmarks, ear_h, ear_w)
    symmetry = mirror_point(payload.selected_point, ear_w, ear_h)

    return {
        "ear_width": ear_w,
        "ear_height": ear_h,
        "piercing_detected": piercing,
        "validation": validation,
        "symmetry": symmetry,
        "landmarks": landmarks
    }

