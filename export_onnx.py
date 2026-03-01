import torch
import torch.nn as nn
from torchvision import models

# Parameters
IMG_SIZE = 224
DEVICE = torch.device("cpu") # CPU is fine for export
SAVE_PATH = "model_refined.pth"
ONNX_PATH = "model_refined.onnx"
NUM_CLASSES = 3

# Load Model
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
model.eval()

# Export
dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
torch.onnx.export(
    model, 
    dummy_input, 
    ONNX_PATH, 
    verbose=False, 
    input_names=['input'], 
    output_names=['output'], 
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)

print(f"Model exported successfully to {ONNX_PATH}")
