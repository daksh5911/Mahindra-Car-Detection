import os
import glob
import base64
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from ultralytics import YOLO

app = FastAPI(title="Mahindra Car Model Object Detection")

# Automatically find best.pt (or best (1).pt, etc.) in the same folder as app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
weight_candidates = sorted(
    glob.glob(os.path.join(BASE_DIR, "best*.pt")),
    key=os.path.getmtime,
    reverse=True
)

if not weight_candidates:
    raise FileNotFoundError(
        f"No best*.pt file found inside {BASE_DIR}. Please move best.pt from Downloads into this folder."
    )

MODEL_PATH = weight_candidates[0]
print(f"Loading custom trained model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

def parse_company_and_model(label: str):
    multi_word_companies = ["Maruti Suzuki", "Rolls Royce"]
    for company in multi_word_companies:
        if label.lower().startswith(company.lower()):
            car_name = label[len(company):].strip()
            return company, car_name
    parts = label.split(" ", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return label, label

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict_car(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # Strict 0.65 confidence threshold ignores people, backgrounds, and non-Mahindra objects
    results = model.predict(img, conf=0.65)
    result = results[0]

    # Draw bounding boxes only if a high-confidence Mahindra car was found
    annotated_frame = result.plot(line_width=3, font_size=1.0)
    _, buffer = cv2.imencode(".jpg", annotated_frame)
    encoded_image = base64.b64encode(buffer).decode("utf-8")

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        confidence = round(float(box.conf[0]) * 100, 2)
        full_label = model.names[cls_id]
        company, car_name = parse_company_and_model(full_label)

        detections.append({
            "full_label": full_label,
            "company": company,
            "car_name": car_name,
            "confidence": confidence
        })

    return {
        "image": f"data:image/jpeg;base64,{encoded_image}",
        "detections": detections
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)