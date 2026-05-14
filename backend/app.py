from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import torch
import torchvision
import base64

from model import load_model

# Initialize Flask
app = Flask(__name__)
CORS(app)

# Load the trained model
model = load_model()

# Map class indices to tumor names (adjust according to your training labels)
class_names = ["Background", "Glioma", "Meningioma", "Pituitary", "No Tumor"]

# Utility function to overlay mask and convert to base64
def mask_to_base64(image, mask):
    """
    Overlay mask on the image and convert to base64 string for frontend display.
    """
    overlay = image.copy()
    color = (0, 0, 255)  # Red overlay
    overlay[mask == 1] = color  # mask == 1 indicates tumor
    _, buffer = cv2.imencode(".jpg", overlay)
    return base64.b64encode(buffer).decode("utf-8")


def predict_tumor(model, image):
    """
    Predict tumor type, size (cm), confidence, and mask.
    Returns:
        tumor_name (str)
        size_cm (float)
        confidence (float)
        mask (numpy array)
    """
    # Convert BGR to RGB and to tensor
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_tensor = torchvision.transforms.functional.to_tensor(img_rgb)

    model.eval()
    with torch.no_grad():
        outputs = model([img_tensor])

    # If no tumor detected
    if len(outputs[0]['boxes']) == 0:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        return "No Tumor Detected", 0.0, 0.0, mask

    # Get highest confidence detection
    scores = outputs[0]['scores']
    max_idx = scores.argmax()
    box = outputs[0]['boxes'][max_idx]
    label_idx = outputs[0]['labels'][max_idx].item()
    confidence = scores[max_idx].item() * 100  # percentage

    # Create binary mask from model mask
    mask_tensor = outputs[0]['masks'][max_idx, 0]  # [H, W]
    mask = (mask_tensor > 0.5).cpu().numpy().astype(np.uint8)

    # Convert bounding box to size in cm (adjust scale as needed)
    x1, y1, x2, y2 = box
    width = (x2 - x1).item() * 0.026  # example: 1 pixel = 0.026 cm
    height = (y2 - y1).item() * 0.026
    size_cm = round((width + height) / 2, 2)

    tumor_name = class_names[label_idx]

    return tumor_name, size_cm, round(confidence, 2), mask


@app.route("/predict", methods=["POST"])
def predict_api():
    """
    Handle single or multiple image uploads.
    """
    if "images" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    files = request.files.getlist("images")
    results = []

    for file in files:
        # Convert uploaded file to OpenCV image
        image = cv2.imdecode(
            np.frombuffer(file.read(), np.uint8),
            cv2.IMREAD_COLOR
        )

        # Handle invalid or empty image
        if image is None:
            results.append({"error": "Invalid image file"})
            continue

        tumor_name, size_cm, confidence, mask = predict_tumor(model, image)
        mask_image_base64 = mask_to_base64(image, mask)

        results.append({
            "tumor_name": tumor_name,
            "tumor_size_cm": size_cm,
            "confidence": confidence,
            "mask_image": mask_image_base64
        })

    return jsonify(results)


@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "Flask backend is running"})


if __name__ == "__main__":
    # Run the Flask app
    app.run(host="0.0.0.0", port=5000, debug=True)




