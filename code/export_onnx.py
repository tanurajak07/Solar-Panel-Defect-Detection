# export_onnx.py
import torch
from torchvision.models import mobilenet_v2

IMG_SIZE = 224
NUM_CLASSES = 6  # Bird-drop, Clean, Dusty, Electrical-Damage, Physical-Damage, Snow-Covered

model = mobilenet_v2(weights=None)
model.classifier[1] = torch.nn.Linear(model.last_channel, NUM_CLASSES)

model.load_state_dict(torch.load("solar_defect_model.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

torch.onnx.export(
    model,
    dummy_input,
    "solar_defect_model.onnx",
    export_params=True,
    opset_version=18,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)

print("ONNX model exported successfully.")