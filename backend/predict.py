import torch
import numpy as np
import cv2
from config import PIXEL_SPACING, CONFIDENCE_THRESHOLD

# Map your class indices to tumor names
CLASS_NAMES = ["Background", "Glioma", "Meningioma", "Pituitary", "No Tumor"]

def calculate_tumor_size(mask):
    """
    Calculate approximate tumor diameter in cm using mask and pixel spacing.
    """
    pixels = np.sum(mask > 0)
    if pixels == 0:
        return 0.0

    area_cm2 = pixels * (PIXEL_SPACING ** 2)
    diameter_cm = 2 * np.sqrt(area_cm2 / np.pi)
    return round(diameter_cm, 2)


def predict(model, image):
    """
    Predicts tumor type, size, and confidence from a single image.
    Returns:
        tumor_name (str)
        tumor_size_cm (float)
        confidence (float)
    """
    # Convert BGR to RGB and tensor
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_tensor = torch.from_numpy(image_rgb / 255.).permute(2, 0, 1).float()

    model.eval()
    with torch.no_grad():
        output = model([image_tensor])[0]

    if len(output["scores"]) == 0 or output["scores"][0] < CONFIDENCE_THRESHOLD:
        return "No Tumor", 0.0, 0.0

    # Use the highest confidence detection
    max_idx = output["scores"].argmax().item()
    mask = output["masks"][max_idx, 0].cpu().numpy()
    confidence = float(output["scores"][max_idx]) * 100
    label_idx = int(output["labels"][max_idx].item())

    tumor_size_cm = calculate_tumor_size(mask)
    tumor_name = CLASS_NAMES[label_idx]

    return tumor_name, tumor_size_cm, round(confidence, 2)


