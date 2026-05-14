import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn

MODEL_PATH = "model/mask_rcnn_tumor.pth"

def load_model():
    model = maskrcnn_resnet50_fpn(
        weights=None,
        num_classes=5   # 4 tumor classes + background
    )

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


